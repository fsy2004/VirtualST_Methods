# Bounded final consistency review of title screening

> Historical English reconstruction of the 2026-09-18 review. Reviewer: journal_requirements. It used only local titles, screening reasons, and identifiers, with no new network retrieval or shared-record edit. It checked first-pass error, not independent dual full eligibility, literature saturation, or scientific efficacy.

## Inputs and mechanical binding

Input snapshot SHA-256:
- literature/title_screening.jsonl: 21336834FD1F2205C081B72EB6C548F073F9BE278496FA8C15D7A59A47253EAB
- literature/screening_queue.jsonl: A5F63168FBA387EF8BF5F4134F8C775AA4B6468C93BF5B85B67962AB997A1FD8

There were 475 screened rows with 475 unique record_id values and 532 queue rows with 532 unique IDs. Every screened ID appeared in the queue. Sorted deduplicated screened_identifiers exactly matched queue.identifiers, with zero mismatches; screened_titles matched queue.titles, with zero mismatches and no blank title. Every screened row had screening_depth=title_only and status=provisional_title_triage_not_final_eligibility.

Eleven screened rows had empty identifiers: META0495, META0503, META0504, META0515, META0520, META0523, META0527, META0528, META0530, META0531, META0532. Their emptiness agreed with the current queue, but that is not durable identity proof. Binding should use title and original source/query anchors, not only renumberable META IDs. Add DOI/PMID or equivalent later; equality of empty identifier sets is not a merge rule.

## Actual manual scope

The reviewer read all 48 exclude_out_of_scope titles and reasons. Thirty-eight had initially been screened by another agent, so those received an independent second title look; ten had originally been screened by this reviewer and were self-review, not a second independent screener. A few context_review records were inspected for near-title consistency. Other inclusion or uncertain records were not checked one by one.

No title explicitly saying histology-to-spatial-expression prediction was found directly excluded as an obvious core-method error. A title alone cannot rule out useful data or method components in the full paper. The following were adjudication questions, not completed full-text eligibility.

## Specific issues

META0094 was excluded: "Integrated single-cell whole genome sequencing and spatial transcriptomics reveal latent intra-tumoral heterogeneity in ovarian cancer," DOI 10.1101/2025.10.08.676897. META0346 was context_review: "Integrated Single-Cell Whole-Genome Sequencing and Spatial Transcriptomics Reveal Intratumoral Heterogeneity in Ovarian Cancer," DOI 10.1158/2767-9764.crc-25-0795. The titles were near-identical. The latter was retained as paired multiomics resource/orthogonal-reference context, while the former was excluded as biological rather than algorithmic work. Titles did not establish whether they were one family or preprint/publication versions, but the background rule had differed. The reviewer proposed changing META0094 provisionally to context_review or uncertain and adding possible_same_study, checking authors and primary text before linking versions. Do not merge or count independent evidence yet.

The threshold for contextual background also differed: META0029 (MPN evolution plus single-cell/spatial multiomics) was excluded while META0330 (lung lineage/plasticity plus spatial multiomics) was retained for composition/state; META0059 (ovarian tissue-quality multiomics/AI review) was excluded while META0031 (endometrial-cancer multiomics/AI review) was retained as a cross-field lead; META0475 (spatial transcriptomics in plants) was excluded while META0468 (neuroscience) and META0482 (glomerular disease) were retained as ST-use background. A consistent one-sentence context_review rule should state which registered question receives a theory, measurement, usable-data, or validation lead. If the title cannot tell, use uncertain. Species and disease can affect relevance, but cannot silently become hard exclusions. Broad omics reviews need not enter the core method table.

Besides META0094, three bounded recalls to uncertain were proposed pending abstracts: META0029 for spatial-multiomics lineage/state, META0059 for AI/multiomics tissue-quality measurement, and META0475 for early ST technical lineage. This aligned a conservative title threshold; none was deemed full-text eligible, and no other title forced retrieval as an obvious core omission.

Some exclusion reasons said more than a title could establish, for example META0026 "does not involve target or adjacent computational task" and META0068 "is not H&E spatial expression or adjacent omics inference." Those may be correct after reading, but title-only evidence supports merely "no visible lead to the target task." The title_only/provisional tags reduced misuse; final exclusion requires abstract or full text.

## Conclusion and lead disposition

Binding checks passed for the snapshot, with missing identifiers needing future verification. All 48 exclusions were read. One possible version pair had inconsistent screening, and background threshold and wording needed alignment. The reviewer did not audit full text, date truth, DOI ownership, author-version lineage, or all 475 judgments, so this did not complete a systematic-review eligibility assessment.

The lead accepted four cautious recalls: META0094 became context_review; META0029, META0059, and META0475 became uncertain. Each original decision, reason, and screener remained in decision_history and root review was registered. META0094 and META0346 received only an unverified similar-title link, without merging. The hashes above identify the pre-revision snapshot; post-revision identity was checked again. All remaining exclusion reasons still mean no relevant clue visible from title, not proof the full paper lacks a relevant method.