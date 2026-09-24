# Evidence and experiment contract v0.1

> Historical English reconstruction of the 2026-09-18 pre-rewrite snapshot. This document records the contract as it stood then; the rewrite is not a new registration or execution.

At this date the project had literature evidence only and had not selected real data. The following rules apply across the project. Primary endpoints, patient counts, and resource budgets remain to be specified after the main problem is defined; an empty template is not a completed registration.

## Data identity, role, and access history

Each data record requires resource, version, accession, source patient, source block, section, region, and spot. Retain unknown values as unknown. Rehosted data, adjacent sections, and the same specimen on different platforms must be grouped by their common source. Raw hashes and image similarity help investigate identity but cannot replace source records.

If source independence cannot be established, isolate conservatively and narrow the inference. A slide ID must never substitute for an unknown patient ID. During development, group by patient and source in an appropriate nested assessment, and fit each learned step only within its assigned training boundary.

Assign each resource the role development or sealed_confirmation. Log who saw labels or results, when, and which decisions used them. Open confirmation data only after method, preprocessing, reference, panel, exclusions, thresholds, analysis, and allowed run count have been frozen. If confirmation feedback changes the method, reclassify that material as development and preserve its use history. A new confirmation requires genuinely independent data; relabeling a seen set does not restore its unseen status.

## Fitting boundaries and deployment information

For every processing step, record whether it is a fixed rule or a learned parameter, its fitting IDs, validation IDs, inputs required at inference, and output dependencies. This includes gene selection, normalization parameters, batch correction, references, deconvolution, proxy labels, calibration, and all nuisance models.

Declare whether H&E-only inference includes a fixed external reference, coordinates, tissue type, or adaptation to unlabeled target-domain images. H&E-only inference cannot access target-sample RNA, RNA-derived labels, or features built from those data. A task using target RNA or an anchor must be named and reported as a distinct information tier; disclosure alone does not make it H&E-only. Audit whether target genes participated in construction of composition labels.

Under strict cross-fitting, refit the relevant nuisance processing within each required inner fold. An outer development result reused to revise the method is adaptive development evidence, not an unbiased final test.

## Pretraining and fair comparison

Register encoder version, training-set description, confirmed patient or slide overlap, and any overlap that cannot be checked. Public availability of a foundation model does not establish nonoverlap.

Comparisons must include applicable strong official baselines, direct transfers of relevant theory, and simple alternatives such as a mean predictor or ridge regression. Match patient grouping, gene rules, image scale, training and deployment information, and reasonable tuning opportunity. Distinguish an author's native method from a matched adaptation; do not describe a modified comparator as a reproduction of the author's original result.

## Estimand, reference measurement, and inference

Define latent abundance, observed counts, normalized expression, program score, cell composition, sensitivity set, and predictive interval separately when relevant. Measured ST is a reference affected by counting, capture, spatial scale, and registration error. RNA-derived composition and model residuals are not independent ground truth for cell state.

The patient or donor is ordinarily the outer inference unit. Preserve slide and spot dependence within it, and aggregate seeds before patient-level analysis. Before each experiment, set the key comparison, expected effect direction, endpoints, pairing, handling of missing or constant genes, multiplicity plan, and stopping rule. Attractive results cannot justify changing the panel or dropping patients afterward.

## Minimum run registration

Record run_id, hypothesis_id, status, protocol_commit, data_manifest_hash, split_hash, config_hash, code_commit, environment, seed, fit/selection/evaluation boundaries, time/storage/compute ceilings, actual resource use, outputs and logs, every failure, and every deviation. Do not create a successful placeholder before a run occurs.

Also register cumulative limits and use for configurations, tuning attempts, runtime, storage, and repetitions at the candidate or stage level. A sequence of individually compliant small runs cannot bypass the aggregate budget. Enter every tried dataset, endpoint, preprocessing rule, gene panel, reference, model, threshold, and subgroup in the degrees-of-freedom ledger. Stop expansion and report the uncertainty when the budget expires.

For each candidate, retain the simplest competing explanation and a falsification path, using capacity, label, and reference controls; pairing permutations; proxy-error checks; and scale or tolerance perturbations as applicable. A worse ablation score is not, by default, proof of mechanism. Start the assumption ledger in the candidate table with each assumption's source, necessity, testability, and consequence of failure; refine its mathematics after selection.

## Retention and cleanup

Preserve the raw-input index, source and license, patient mapping, frozen protocol, important configurations and seeds, logs, positive and negative results, and the complete choice history. Keep the raw responses from this round under work/metadata locally. Register query, time, response hash, and extracted metadata in the repository. The query can be reconstructed, but a changing source may not reproduce the same response, so do not delete the raw response solely because the query is recorded. This round authorized no cleanup: do not automatically remove old projects, failed runs, or key evidence. If a cache exceeds its budget, stop additions and produce a concrete inventory. Do not redistribute full papers or abstract snapshots through GitHub.