# Incremental check for the direction decision, 2026-09-19

**Integration note.** Access and pending-merge statements below describe this search subtask when it ended. Its additions were subsequently recorded in `extractions/direction_20260919.json` and merged into the unified registry (62 entries). Its six operations were mapped into `search_direction_20260919.jsonl` without new network requests. The current decision material is `outputs/DIRECTION_DECISION_20260919.md`; this file is not an automatic execution queue.

The work took place 2026-09-19, Asia/Shanghai (local clock read 10:34), to inform direction choice rather than replace a unified search freeze. PLAN v0.6, STATE, and project candidate material were reread first. Actual use equaled the budget: **2/2 keyword queries and 4/4 original-site reads**. There were no data, source, or weight downloads, training, installation, or third-party code execution. This file was the only new subtask file; the shared registry and PLAN were not changed by that agent.

## Effect on the then-current recommendation

The research-priority recommendation remained **falsify a narrowed N1 first, with N3 as fallback**. This did not establish a defect, select the mainline, or prove a new method.

The precise N1 question is whether patient/source context changes a model's local morphology–expression relation enough to distort local spatial ranking or expression calibration in unseen patients. A patient-level expression mean shift alone **cannot explain all PCC changes**: HistoGPA computes each gene's PCC over spots within each test slide, and adding the same constant to all predictions on that slide leaves PCC unchanged. This is metric algebra, not a project real-data result. Test local ranking, absolute/normalized expression error, and patient context separately rather than calling a mean bias missing local information.

HistoGPA already uses whole-slide context to modulate local morphology and gene priors. It is therefore an N1/A1 mechanism comparator. Its existence does not eliminate the direction, but adding patient/whole-slide context alone is not novel; its published results also do not prove the new problem completely solved. If a fair patient-independent simple model or an existing method explains and repairs the loss, stop new-algorithm development for this problem.

For N3, an ISBI 2026 accepted-manuscript abstract added a more direct competitor than a generic “uncertainty quantification” lead: it claims conformal calibration in spatial transcriptomics with covariate shift and subgroup fairness. Its full conditions were unread. Neither accept its guarantee nor keep defining competition only by UTOPIA/STimage. A subsequent N3 read should prioritize its estimand, patient split, shift conditions, and comparators; the lead does not automatically rule out N3.

## Evidence read, with depth

| Source and existing relation | Actually observed | Implication and unknown |
|---|---|---|
| [HistoGPA, arXiv:2607.24364v1](https://arxiv.org/html/2607.24364), page dated 2026-07-27; existing `histogpa_2026` | Parts of §Method and §Experimental Setup, web L97–166. Whole-slide context modulates local features/gene priors; two HistoPrism slide-level configurations; 1,500 training-selected HVGs; per-slide gene PCC over spots; top 50 selected by measured test-slide variance; validation loss selects checkpoints. | Recheck, not a new study. Patient mapping, implementation, and matched strong baselines were not audited; no patient-transfer or patient-background disentanglement proof follows. Retain the full 1,500 panel and training-only selection: the test-adaptive top 50 is not proof of leakage throughout training. |
| [Towards Spatial Transcriptomics-driven Pathology Foundation Models, arXiv:2602.14177](https://arxiv.org/html/2602.14177), existing `META0309` | Site returned a title and metadata in a 744-line page, but the combined response did not expose full-text passages for review. Search abstract mentions SEAL and OOD only as leads. | Do not upgrade reading depth. Training, patient, and external-validation facts cannot be extracted from snippets. |
| [Uncertainty Quantification for Multimodal Generation in Cancer AI, UCL accepted-manuscript page](https://discovery.ucl.ac.uk/id/eprint/10227128/) | Site abstract/metadata name Samiran Dey, Ruby Wood, Partha Basuchowdhuri, Sanjoy Kumar Saha, and Tapabrata Chakraborti; ISBI 2026, conference 2026-04-08 to 11; DOI `10.1109/isbi61048.2026.11515703`. Abstract claims conformal generative-uncertainty calibration and lists TCGA/CPTAC/STImage with covariate-shift and subgroup analyses. A 276 kB accepted-manuscript link was visible but its PDF was not read. | The title/DOI/page ID were not then found in literature/manifests, so this was a new formal-source candidate awaiting merge and version audit. These are author abstract claims only. Inputs, estimand, patient independence, mathematical conditions, code/license, and actual effects were unknown. |

UTOPIA and STimage remained directly audited N3 competitors under `b02_uncertainty.md`; their texts were not reread, and earlier records were not changed here. The UCL item made a “only two strongest competitors” statement untenable, but current reading could not rank the three.

## Complete operation record

The engine was `web.search_query`, with no date/domain filter arguments. Queries included 2026, and only primary sources were used for factual checks. The intended time horizon was direction-relevant work visible through 2026-09-19; an index date was not treated as publication date.

| ID | Type | Exact query or URL | Returned depth |
|---|---|---|---|
| DR-Q01 | Keyword | `histology spatial gene expression prediction patient specific shared domain generalization 2026 disentangle` | Together with Q02 returned 27 displayed URLs. The tool did not supply total hits or per-query ranks, so database hit counts are unknown. |
| DR-Q02 | Keyword | `histology spatial transcriptomics prediction uncertainty conformal cross patient 2026 UTOPIA STimage` | Same combined response; snippets located sources only, and a secondary encyclopedia result was not used as evidence. |
| DR-R01 | Original site | `https://arxiv.org/html/2607.24364` | Successful; Method and Experiment text visible through L185, not full text/supplement/code; page marked v1. |
| DR-R02 | Original site | `https://arxiv.org/html/2602.14177` | Successful page request, but the combined tool output exposed only metadata; no readable body in this round. |
| DR-R03 | Original site | `https://discovery.ucl.ac.uk/id/eprint/10227128/` | Successful metadata view; next row separately retrieved the abstract. |
| DR-R04 | Original site | Same URL, `lineno=25` | Successful 75-line view; L28–47 showed title, authors, abstract, conference/DOI, and accepted-manuscript status. Budget ended before opening PDF. |

These responses remain traceable in the tool session; no full-text cache was saved. This file records URLs, visible windows, and limits, not a nonexistent cache hash. Twenty-seven displayed URLs are neither 27 included papers nor 27 new families.

Other rediscovered leads were STAG (`stag_2026`), Morpho-FM (`morphofm_2026`), GenAR (`META0018`), and PSSD (`META0014`), without new full-text evidence. The search also returned an [STevs CVPR 2026 official PDF](https://openaccess.thecvf.com/content/CVPR2026F/papers/Liu_Predicting_Gene_Expression_in_Spatially_Resolved_Transcriptomics_Across_Samples_Through_CVPRF_2026_paper.pdf) and [Cross-Slice Knowledge Transfer, arXiv:2603.22821](https://arxiv.org/abs/2603.22821). Neither was read, and their titles do not establish that N1/N3 was solved. Family-level deduplication against the whole metadata queue remained incomplete.

There was no independent-patient failure result, proof of priority, or search saturation. N1/N3 were only reviewable research priorities at this historical point; the user would choose the mainline. A1–A3 remained frozen. If N1 loss is entirely repaired by splitting/preprocessing or a strong representation, it is not a substantive new method. If a direct N3 competitor solves the task under equal information, narrow the question or return to candidate comparison rather than adding modules mechanically.
