# Initial task and evidence map

**Cutoff 2026-09-18; initial/open.** This is an incomplete classification and audit, not an exhaustive review or method ranking. Item-level sources and reading depths are in `studies.jsonl` and the audit files. Methods without deep reading are location leads only.

## Classify by estimand and information available at deployment

| Task | Estimand | Typical new-sample input | Located examples | Evidence needed |
|---|---|---|---|---|
| Spot expression prediction | Expression/count/normalized expression at a specified capture scale | H&E, sometimes coordinates and a fixed reference | ST-Net, Hist2ST, TRIPLEX, DeepSpot, CHRep | Out-of-patient error, training-only processing, panel/scale, no target RNA. |
| Conditional generation | Conditional expression distribution or random draws | H&E plus fixed training prior | STFlow, DriftST, Program-space Diffusion | Calibration of draws and separation from point prediction; stochastic diversity is not correct uncertainty by itself. |
| Reference retrieval/reconstruction | Expression mapped from an available expression library | H&E plus training/external expression library | BLEEP, OmiCLIP/Loki | Reference independence, unseen-state/extrapolation limits; this is not reference-free reconstruction. |
| Expression completion | Missing expression beyond measured genes/regions | Local RNA, target panel or anchor, possibly H&E | Some STPath settings; GHIST+ lead | Which target RNA is visible, masking boundary, and missingness mechanism. |
| Super-resolution | Allocation of coarse measurements to a fine spatial scale | Same-sample ST plus H&E, with some image-only scenarios | XFuse, iStar, iSCALE | Total preservation, independent fine-scale reference, aggregation error, registration; visual sharpness does not validate cell expression. |
| Registration/3D reconstruction | Positional correspondence and cross-section molecular fields | Serial images and sparse molecular sections | Some iSCALE modules; Spaceland lead | Alignment error and true missing-section tests, separate from new-patient no-RNA prediction. |
| Cell-level expression | Cell RNA or a defined program score; cell type is an auxiliary/separate target | H&E with cell locations from preprocessing/model and possibly a fixed scRNA reference | GHIST, sCellST, GC-MoE, TissueFormer | Localization/transcript-assignment error, cell truth, patient independence; spot accuracy or type-classification accuracy cannot stand in for expression accuracy. |
| Deconvolution/composition | Cell mixture/proportion or spatial abundance | RNA or H&E depending on task | STASCAN and neighbors | RNA-derived composition is not independent biological truth; normalized weights are not necessarily physical cell proportions. |
| Spatial multi-omics | A specified modality's expression, joint representation, or modality conversion | Image plus one or more measured modalities/references | H2O lead | Actual inference inputs, missing-modality scenario, assay-specific measurement error. |
| Bulk-supervised local map | Latent local expression | Bulk RNA in training, H&E at inference | HE2RNA/SEQUOIA neighbors | Identifiability of weak-supervision localization; bulk accuracy does not prove spot accuracy. |

One method may occupy several rows and needs a separate contract for each experimental setting. Algorithmic form alone does not establish progress: local regression, spatial/multiscale context, cross-modal alignment/retrieval, conditional/program-space generation, and foundation/multimodal pretraining coexist rather than form one ordered ladder.

## Evidence most immediately relevant to study design

| Question | Read evidence and type | Supported scope | Contrary or unresolved evidence | Grade |
|---|---|---|---|---|
| Increment from complex architectures versus representation confounding | STP-Bench text, a 2026 single-patch baseline, skin-benchmark abstract | Author comparisons argue for serious controls with simple representations and linear models. | Tasks, preprocessing, and reproductions differ; not every complex method is ineffective. | D1; cross-study source independence incomplete. |
| Evaluation affected by splits, processing, or selection | 2025 benchmark, BLEEP, HEST, DriftST, Program Diffusion text | Some reported protocols differ from this project's strict out-of-patient contract. | Bias magnitude was not rerun; an unreported inner step is not automatically absent. | D1 process observations; harm unknown. |
| Existing uncertainty competitors | STimage and UTOPIA official material, paper/abstract | Uncertainty is not an untouched topic; information budgets and calibration objects differ. | UTOPIA theorem/calibration were not yet fully audited; transfer guarantee cannot be promised. | D1, partly abstract only. |
| Cell versus spot recoverability | GHIST task audit; skin benchmark abstract | Match scale and independent truth; cell failures can motivate a spot hypothesis. | No project empirical separation of spot composition and state. | Adjacent D1 plus task inference D0. |
| Reference and target-RNA budgets | GHIST fixed reference, iSCALE target ST, UTOPIA ROI, GHIST+ lead | Audit the available information in each setting. | Need for a reference in one mode does not imply need in every mode; these examples do not measure how often papers conflate tasks. | Scenario-specific D1, unread D0. |
| Pretraining overlap, registration/noise, rare regions | Discussion and resources across papers | Audit leads only. | Inability to verify overlap is not confirmed contamination; lack of reporting is not proof of omission. | Mostly D0. |

`D0` is a lead/inference; `D1` is an original-text report or checkable procedure; `D2` requires multiple studies with verified independence; `D3` is this project's independent reproduction. This round produced no D2/D3 conclusion about a performance defect.

**B02 correction.** Selected UTOPIA Methods/Results were subsequently obtained. The older “full conditions unavailable” limitation narrows to incomplete audit of full theoretical applicability, supplements, and actual configuration; its N1→N2 cross-person example and unpublished feature batch correction were registered. Pinned STP-Bench and 2025-benchmark source paths added conditional counterevidence, preventing a default paper rule from being projected onto every task. Five new conference records initially had index metadata only, not full-method validation. Use `b02_*` audits and unified records for the later evidence boundary.

## Version and citation boundaries

- STimage by Tan/Nguyen, the `stImage` YuWang-VUMC tool, and the STimage-1K4M dataset have similar names but are distinct.
- GHIST and its 2024 preprint can share a family; GHIST+ is a subsequent study lead, not an automatic version of the old paper.
- HEST paper dataset size and current repository version are recorded separately; numbers from different release dates cannot replace one another.
- GenST's PMLR page lists 2026-09-27, later than this cutoff. An earlier OpenReview version is a lead with unresolved date/linkage. The timing conflict is retained; formal publication by cutoff is not confirmed.
- A Europe PMC forward-citation interface for the 2025 benchmark returned 51 records, entered in metadata and title triage. At this initial point, individual citation relations, relevance, and versions had not all been checked. OpenAlex rate-limited the same seed with 429. Backward tracing located selected references in read core papers, not a systematic completion.

Identifiers, authors, and source text control these relations. Structured deduplication initially merged only identical identifiers; same-title records with different IDs stayed pending instead of being passed off as confirmed families.

## B03 coverage revision

Author arXiv texts were later obtained for the five conference leads, while differences from proceedings remained open. This clarified HINGE conditional generation, CPNN reference-driven spot/slide work, FEAST smoothed expression, PixNet dense prediction, and cell-niche distillation. Existing queue studies CPS (coordinate completion), MISO (noise/multiscale), DeepPathway (pathways), and BiSCALE (bulk+spot supervision) were added to the comparisons without ranking across information budgets. Earlier B02 statements “conference index only” and “none of the 51 checked” are historical statuses.

The saved forward snapshot included its seed; 50 nonseed records and three version pairs yielded 47 provisional family groups. Seven original-version citation relations were confirmed, others unresolved. B1 structural audit and HER2ST–HEST linkage provided a data entry and deduplication evidence, not D3 evidence of a performance defect. No candidate had independent scientific-effectiveness evidence.

## B04: selected questions and theoretical sources

The user selected N1/N3; see `outputs/B04_THEORY_TO_METHOD.md` for their then-current paradigms. N1 connects within/anchor/DRO/difference-regression conditions; N3 connects hierarchical conformal, CRC/LTT, and 2026 work on selection/nonmonotone risk. Theory sources are separate from virtual-ST prediction methods and are not counted as new algorithms by item number.

Task corrections: CPNN's bulk task uses cell2location consistency, while its spot task uses PCC and prototype regularization. The ISBI 2026 accepted manuscript uses target-cohort calibration labels for CPTAC; STImage patient mapping is not supplied. Target-RNA calibration, H&E-only deployment, reference reconstruction, and post-selection guarantees cannot be merged as one task. New analytic counterexamples delimit conditions, not independent real-data failures. A2/N2 were not advanced; see `alternatives_b04.md`.
