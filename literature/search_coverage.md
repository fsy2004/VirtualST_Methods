# Search coverage, counts, and omissions

## B07 implementation-resource increment, 2026-09-19

Zero keyword queries and eight official-resource/API reads brought the running total to **121 keywords / 447 operations**. They closed the already registered ST-Net original metadata/file list and pinned Phikon license; no paper family was added. The 89 source families / 93 extraction observations and unsaturated-literature status remained. Six reads succeeded with content, one was HTTP 404, and one had HTTP 200 carrying application error 400. Cache totaled 887,040 bytes. Actual per-response hashes were checked and public `response_sha256` fields added without rewriting original queries. The ST-Net mapping of 68 slides and 23 patient labels across 273 files is complete as metadata, not proof of patient/tissue-block independence. See `search_b07_resources.jsonl` and `resources_b07.json`.

## B06_METHOD increment, 2026-09-19

Targeted N1/N3 mechanism and 2026-neighbor work used **24 keywords + 52 direct reads = 76 operations** against a 24/56 budget, bringing the running total to 121/439 before B07. Four `search_b06` logs include failures, technical definitions, and repository metadata, not 76 full-text papers. The lead agent's four queries were locating queries and added no study extraction. Official Content Types and Reporting standards succeeded; three aims/submission reads failed and remain logged. Cache states are in the logs; total database hit counts were unavailable.

The updated registry had **89 families / 93 extraction observations**, a net B05 increase of 12 families and 13 observations: 11 paper families plus one Biased Urn technical-vignette family, not 12 new virtual-ST algorithms. STFlow deepened within its old family. A 2024 hierarchical-CP paper's 2026 v4 and a 2024 CCLE paper's 2025 v2 retained family years; GenAR's 2025 preprint/2026 publication were one family. Fifty `year=2026` records were field values, not 50 first-publication-in-2026 studies. GenST date conflict remained. The older 994 observations / 532 metadata groups / 475 title screens were unchanged, with 41 groups linked to current registration.

Read topics included conditional-count models/PCGrad, joint generation, excursions, 2026 hierarchical complexity, and functional predict-then-optimize. The complete `gnm` competitor implementation was unread; GenAR 2026 formal body failed; Morpho-FM/STAG and other recent work were partly discovery only. No “nobody has done this” claim follows. Search remained unsaturated; mechanism falsification became the immediate task rather than searching indefinitely.

**Cumulative search cutoff:** actual batches through 2026-09-19 retain their own dates. State is **initial/open, unsaturated**. Query records, metadata observations, identifier groups, registered families, and full-text-confirmed evidence are distinct counts.

## Initial source coverage

| Source | Action/response | Unsupported inference |
|---|---|---|
| PubMed | Broad query 192 PMIDs; 2026-date query 93 PMIDs within the broad set; efetch returned 192 metadata records with queries, translations, URLs, response hashes. | All 192 relevant or full texts read. |
| Europe PMC | Broad query 186; forward-citation interface for 2025 benchmark `MED/39934114` returned 51; two public XMLs obtained for partial audit. | New studies independent from PubMed or all forward citations verified for relevance/version. |
| Crossref | Top 100 ranked for 2026 relevance; a second request returned 429, then `query.title` top 50; API `total-results` 109765 and 781475. | Those very broad totals are domain-paper counts or complete pagination. |
| OpenAlex | Top 100 in 2026 query with API total 9451; DOI-seed query 429. | Complete database search or citation tracing. |
| arXiv | API returned 406; targeted web locating allowed local 2026 full-text/older-method reading. | Successful API or exhausted 2026 preprints. |
| bioRxiv/medRxiv | Date-endpoint availability probe: 30 / 3702 cross-disciplinary items; topical leads via web/DOI/PubMed/Europe PMC; multiple full-text 403s. | The 30 are topical included studies, or date probe is year-long topic/full-text screening. |
| Journal originals | Nature Methods guidance; some Nature Communications and other bodies; some pages needed a noncredential cookie-error URL retry; access barriers remained. | Target-journal requirements met or all supplements read. |
| Official conference libraries | Selected NeurIPS, PMLR, CVF, OpenReview leads; ICLR PDF and some CVF reads blocked. | Full 2026 MICCAI/NeurIPS/ICML/ICLR/CVPR catalog search. |
| Official code repositories | Selected README/license reads. | Installed software, complete source review, or reproduced results. |
| Scopus/Web of Science | Not queried. | Either database unavailable or searched. |

The initial round made **55 targeted queries** (2026 group 18, foundation group 18, journal group 12, lead agent 7). B02 added 11 (conference 8, data 3), total 66. Merged tool results record visible results, not unknown per-query/database totals; `open/find` and API reads are not extra keyword queries. Logs are `search_*.jsonl`. B02 ended at 205 operation records. B02 `operation_id` values were retained and mapped to common `query_id` fields for checking.

**Filter audit:** the journal group actually used `site.nature.com` without a colon and did not pass a tool `domains` filter; old `filters` recorded intent only. `filter_audit` was added without rewriting original queries. Lead-agent ROOT-Q06/07 followed with correct syntax and explicit `nature.com` filtering. Original-source checks support specific claims, not complete journal coverage.

## Counts and deduplication

Machine-checkable current build counts at the initial stage are in `../manifests/literature_build.json`. The first 994 API observations were grouped by exactly identical identifiers into 532 metadata groups, removing 462 repeat observations; preprint/formal study-family merging was incomplete. Thirty groups were bioRxiv availability probes, not topical inclusions.

After B02, `studies.jsonl` held 53 registered entries (48 initial plus five conference leads), covering methods, benchmarks, resources, neighboring software, and shallow leads. They were not 53 deeply read independent algorithms. Eighteen had partial body review and four partial static-code review, with overlap. Thirty-five `year=2026` records still included GenST's future-date conflict and Hallinan's 2025 first version/2026 update. Item `reading_depth`, `evidence`, and `unknowns` determine claim scope. Metadata queue and registry link by identifier and cannot be added together. Similar title/name alone did not merge records; `possible_publication_doi` and other uncertain links remained open. Raw extractions preserved every observation and conflicting field.

One-person title triage covered 475 records with disjoint assignments, saved as `title_screening.jsonl` and `screening_build` manifest. Among 532 groups, 30 were probes and 29 had already linked to targeted registration; the other 473 were screened. Two of the 475 also linked to registration. Thus no unlinked topical discovery record lacked title triage, but formal inclusion was unfinished. The `screening_build` manifest governs category counts: `include_for_fulltext` is not final inclusion; `context_review` is adjacent context/resource; `exclude_out_of_scope` is a reasoned provisional title judgment; `uncertain` remains. Independent review checked identity and obvious consistency of all provisional exclusions, not a complete dual independent screen. Original judgments and review history remain. Eleven no-ID records were bound by title only, without thereby establishing family identity.

## Open work and sequence at that stage

1. Move title-triaged leads into abstract/full-text review, first checking UTOPIA conditions, strong comparators, and new benchmarks' split/panel/selection code. Preserve access limits and public API alternatives; 475 title decisions are not inclusion results.
2. Fill official conference-source queries and September 2026 gaps; forward/backward-trace relevant seeds and verify actual citation/version links for the 51-record snapshot.
3. Reconcile preprint/formal differences, especially GenST, SpaRED/title change, STimage, and resource versions; DOI-encoded date is not release date.
4. Map source accession→patient→block→slide, data/weight licenses, and pretraining overlap, starting with small metadata rather than large downloads.
5. Run dated incremental rounds and record new families, versions, and task categories. New items were still appearing; no consecutive low-increment rounds supported a freeze or priority-absence claim.

Previously observed split/preprocessing issues do not automatically establish a mainline. Quantify harm and residual limitation after strongest existing solutions. `candidates.md` retains comparisons; A1–A3 remain frozen.

## B02 increment and remaining coverage

B02 was a second, discriminatory batch on the same day, not another complete search round. Of five registry suggestions, four CVPR titles were absent from current registration/exact-title queue and one CVPRW title was already `META0357/0360`, with lineage pending. No new task category or conference-method full-text audit was confirmed; entries were metadata/`discovery_only`. A small visible increment cannot imply saturation. CVF direct reads gave 403; ICML was a JavaScript shell; MICCAI limited; OpenReview verification/API 403; NeurIPS dates timed out. Europe PMC provided UTOPIA body, correcting an initial original-site access limit, though supplements/theory references remained unread. GenST was visible before cutoff but listed a future 27 Sep publication date. The 51 forward-citation links had not yet been itemized and verified in B02.

## B03 increment (2026-09-18 snapshot)

Eight keyword queries and 53 direct reads, including three registered B1-component acquisitions by the lead agent, totaled 61 operations and brought cumulative totals to **74 keywords / 266 operations**. Logs preserve original fields and unified cache/hash aliases. Failures or restricted responses are not counted as text read. Eight manual registrations came from existing queues; five conference records advanced to partial author full text. Registry: 61 entries, 29 partial bodies and five partial static-code reviews (overlap); 41 `year=2026` records with date/version limits. The 994 observations/532 groups/475 title triages were unchanged; 39 groups then linked to registration (plus 30 probes), with all 463 unlinked discovery groups title-routed. Twelve title-screened records overlapped registration and cannot be added.

The 51 saved forward records were screened item by item: one seed itself; 50 nonseed; three verified version pairs yielded 47 provisional groups; seven original-version citation relations and one separate later-version relation confirmed; 43 nonseed original-version links still open. Seven matches to the older registry used the `f0619d5` snapshot, not the later unified count. Zero new titles from rereading an old list is not incremental search saturation. CVF restrictions were not bypassed; five conference leads advanced through author arXiv. SpatialEx remained abstract/reference preview, EPS body blocked, and proceedings differences, code, complete citation tracing, and September gaps remained. One exact HER2ST–HEST crosswalk did not establish all resources independent. Continue bounded deep reading and real development preparation, not infer journal fit or mainline success from counts.

## Earlier 2026-09-19 direction-decision increment (historical)

Two keywords and four original-site reads raised totals to **76/272**; `search_direction_20260919.jsonl` and `direction_refresh_20260919.md` give read/unread details. Two merged queries showed 27 URLs without database total or full per-query rank, not 27 new papers. Body responses were not cached separately, so no cache hash exists. HistoGPA was an existing record recheck; SEAL returned only metadata, no body. Dey et al. ISBI 2026 was one new abstract-level registration: 62 records, 42 `year=2026`; partial bodies 29/static code five unchanged. Version lineages incomplete; older 994/532/475 counts unchanged. Registration-build cutoff advanced to 2026-09-19 while title-triage history stayed 2026-09-18. At that snapshot, user selection of a defect was next; D016 later completed it. Search should target gaps that could change that choice, not postpone decision material until all literature is collected.

## B04 theory-transfer increment, 2026-09-19

After user selection of N1/N3, **18 keywords + 59 original-site/source/API reads = 77 operations**, cumulative **94/349**. Reads included HEAD/GET, failures, and partial windows, not 59 full texts. Search provided no total hits. Four `search_b04` logs specify type, URL/query, cache status. The lead agent again used literal `site.nature.com` without a colon for an official query; it had no effective domain filter and was not rewritten, and direct official aims access failed.

Fifteen families entered registration: 14 theory sources and one earlier SEAL title upgraded, not 15 virtual-ST algorithms. Registry became **77 families / 80 observations**, with 46 `year=2026`, 44 partial bodies and five partial code reads (overlap); 994/532/475 stayed fixed, 40 groups linked. CPNN, ISBI, and HistoGPA updates stayed within exact-identifier families. Conflicting fields remain in extraction observations. Rendered date differences did not create new papers. Stage-1 search remained unsaturated; theory counts are about selected questions, not field saturation. Conference, September, version, supplement, and citation gaps persisted; mechanism-specific work should proceed rather than endless generic search.

## B08 innovation-mainline deep-review increment, 2026-09-19

B06/B07 complete operations are in their search/audit logs; B07 ended at **121/447**. B08 added **20 keywords + 59 direct reads** (including failures, HEAD, small metadata) = 79, cumulative **141/526**. Database total hits unavailable, and a direct read is not a full-text paper. Four `search_b08` logs and `innovation_*_b08` record versions, failures, and reading depth separately.

Registry advanced from 89 families/93 observations to **103 families/111 observations**: 18 new extraction observations, net 14 families, including theory/technical documents and adjacent tasks rather than 14 new virtual-ST methods. Program-space Diffusion, STimage, and STFlow deepened within existing families; S2 formal/preprint observations merged as one DOI lineage. S2 formal year was 2025 and TISSUE formal year 2024, not first 2026 discoveries. Fifty-eight `year=2026` values are not 58 first-public-in-2026 papers, and GenST timing conflict remained. Old 994/532/475 counts unchanged; 42 metadata groups linked to manual registration.

Gaps partly addressed were TISSUE, S2-omics, SpatialFinder, and 2025/2026 decision theory, gradient protection, and program-space prediction neighbors. TISSUE formal-body differences, S2 2026 change record, GenAR conference/journal final, STevs body, and some new methods' source/patient maps remained open. Local analytic concerns about theory papers do not constitute independent whole-paper re-review. Search was still unsaturated. Further reading should answer gaps that materially affect N1/N3 mechanisms or evidence requirements, rather than delay algorithms and real falsification for a claim of completeness.

The priority-question increment on 2026-09-19 used **2 keywords + 3 direct page/window requests = 5**, cumulative **143/531**. HistoGPA Method/evaluation was reread; STimage page locating succeeded but a targeted window failed through IDP, leaving the B08 formal-XML depth unchanged. No families or observations were added: 103/111. Snippets supplied no new mechanism conclusion or saturation. See `search_priority_20260919.jsonl` and `outputs/N1_N3_PRIORITY.md`.

## B09/B10 targeted mechanism increment, 2026-09-23

B09 used zero keywords/six direct reads; B10 two/six: eight operations total, cumulative **145 keywords / 545 operations**. B10 added one reliable computational-theory family, reaching **104 families / 112 observations**; a separate withdrawn lead remained an exclusion record. `n3_b10_transfer.md` and `search_b10_root` give version and depth. This was neither a field-wide new search nor evidence of saturation, and added no full-text cache, data, model weights, or independent scientific reproduction.
