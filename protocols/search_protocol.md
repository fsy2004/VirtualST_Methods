# Unified literature search protocol v0.1

> Historical English reconstruction of the pre-rewrite snapshot. The search and screening states below are those recorded on 2026-09-18; this rewrite adds no search or screening.

Created and first run on 2026-09-18 (Asia/Shanghai), with that date as the initial cutoff. The first round remains open and has not been frozen. No lower publication-year bound applies; emphasize 2026-01-01 through the actual cutoff and trace foundational studies.

## Question and eligibility

The core task is predicting spatial gene expression, especially at spot level, from H&E or other histology. Adjacent work on cell-level prediction, imputation, registration, super-resolution, generation, deconvolution, reference-guided reconstruction, and spatial multiomics enters the taxonomy without automatically becoming a like-for-like comparator. Include original methods, relevant benchmarks and resources, and studies that reveal defects or assumptions. Use reviews to locate and trace primary work, not as primary performance evidence.

Record only nonspatial bulk-expression prediction or prognosis classification as adjacent or excluded, with a reason. A search hit alone does not establish inclusion. Lack of code is not an automatic exclusion; impose no language restriction. If full text is unavailable, retain metadata and the access limitation.

Title screening only assigns a next review step. A context_review decision must state which registered problem the paper may inform through theory, measurement, data, or validation. Retain uncertain when the title alone cannot decide. Species or disease alone is not a new hard exclusion rule. A provisional exclusion means the title revealed no relevant lead, while final adjudication requires the applicable abstract or full text. A review reversal retains the original decision, reason, and screener. Similar titles create a possible_same_study link, not an automatic merge. Background records from the first round still require a common abstract-stage check.

## Sources and planned queries

1. PubMed: ((histology[Title/Abstract] OR histopathology[Title/Abstract] OR "H&E"[Title/Abstract] OR "tissue image"[Title/Abstract]) AND ("spatial transcriptomics"[Title/Abstract] OR "spatial gene expression"[Title/Abstract]) AND (predict*[Title/Abstract] OR infer*[Title/Abstract] OR virtual[Title/Abstract] OR reconstruct*[Title/Abstract])). Run a 2026 date-limited variant and a simpler broad query separately.
2. Crossref/OpenAlex: histology spatial transcriptomics prediction; virtual spatial transcriptomics; histopathology gene expression. Separate date-filtered queries from unrestricted historical tracing. Record API ordering, pages, and total hits only where the interface provides them.
3. arXiv: all:"spatial transcriptomics" AND (all:histology OR all:histopathology OR all:"H&E"), with synonyms and a 2026 search.
4. bioRxiv: actually attempt the source site/API and directed search. Log an interface failure; search-engine discovery must not be presented as completed database retrieval.
5. Journal sites, including Nature Methods; official conference libraries, including NeurIPS/OpenReview, ICLR, ICML/PMLR, CVF, and MICCAI/Springer; and official author code repositories.
6. Trace backward from the references of each highly relevant method. Trace forward through accessible citation indexes or publisher sites. Resolve versions through DOI, arXiv/bioRxiv identifiers, author, and title.

For every executed query, preserve full query text, timestamp, source, interface/URL, filters, returned record count, total count or unknown, page range, screening actions, and added records. A web search reports only the results visible to that tool, never a database-wide total.

## Extraction and evidence depth

For each study, record family ID, title, authors, year, DOI or preprint ID, version lineage and publication status, source URL, reading depth, task, inputs and outputs, added information at training and deployment, datasets and patient/slide/source mapping, partitions, pretraining overlap, preprocessing, metrics and statistical unit, baseline fairness, code, weights, license, reproduction status, author claims, direct textual support, researcher inference, independent empirical checks, failures, and unknowns.

Use unknown, not_audited, or not_applicable for missing fields. Reading-depth labels are metadata, abstract, full_text_partial, full_text, supplement, and implementation, and can be combined. A reachable page alone does not establish a full-text audit. Label local static source review implementation_static_partial and a figure or supplement caption review supplement_caption_partial. Neither means that code ran or the supplement was read in full. When a later route resolves an earlier access failure, update the current limitation and retain the dated audit delta.

Deduplicate exact identifiers first, then manually check title and authors. Count study families and versions separately. Use possible_same_study for a related but unresolved pair. Record material differences between preprint and formal publication.

Defect evidence tiers are D0 search lead, D1 author report or primary-text observation without independent replication, D2 reports from multiple independent studies after checking source independence, and D3 independent replication by this project on audited data. Keep unreported results, theoretical risks, and reproduced failures in separate fields.

## Gaps, saturation, and freeze

Separate sources actually queried from blocked sources. Complete backward and forward tracing at high-relevance nodes. Only consider a dated first freeze after two successive incremental rounds find few new key methods and no new task or method classes. Record new families, versions, classes, and unavailable material in each round. This is a coverage diagnostic, not proof of exhaustive retrieval.

This round's output remains initial/open. Update the search incrementally before a mainline decision, model freeze, and manuscript writing. Do not create automatic monitoring. Reassess the route when new work materially changes the defect, mechanism, or evidence requirement.