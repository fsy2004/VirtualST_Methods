# B02: incremental audit of official conference sources

**Date and cutoff:** 2026-09-18. Status is open with access limits. This work supports the PLAN B02 conference follow-up and version check; it neither selects a research direction nor trains a model. Eight keyword queries and 12 direct official-page/API reads are logged in `search_b02_conferences.jsonl`. Two merged query groups each returned 15 visible results, including other years, adjacent topics, and duplicate pages. Results cannot be assigned exactly to individual queries, so per-query counts and total database hits are unknown. Domain filters and `site:` were supplied explicitly. “2026” was a query term, not a database date filter; the cutoff is interpreted separately.

## Conclusions within this round

1. Official conference leads remain beyond the first registry; neither its 48 records nor the access barriers demonstrate saturation.
2. Six bounded integration suggestions were prepared: five candidate entries, one of which (cross-modal distillation) already appeared in the title queue, plus one GenST version update. Zero new methods were obtained as directly readable full text or supplement. New CVPR items retain official index metadata and task leads only; their performance is not extracted as established evidence.
3. GenST has three separate date fields—current page visibility, a future bibliographic date, and an early-version date. Their publication-date conflict is unresolved.

## Coverage and missing evidence

| Intended source | Action | Retrieved | Still missing |
|---|---|---|---|
| NeurIPS/OpenReview | Q01/Q07; NeurIPS 2026 dates page | No new core NeurIPS 2026 item attributable to this merged round; the dates page timed out. | This does not show absence of relevant work. Submission and accepted-paper lists were not fully traversed. |
| ICLR/OpenReview | Q02/Q08; known HistoPrism forum and public API | Forum required browser verification and API returned 403. | HistoPrism status was not independently rechecked here; the full ICLR catalog was not screened. |
| ICML/PMLR | Q03 included PMLR/ICML domains; ICML 2026 papers page | PMLR returned a MICCAI workshop item; the ICML page exposed only a JavaScript shell. | Q03 was not a dedicated ICML catalog query; the ICML list was not obtained. |
| CVPR/CVF | Q04 and four candidate official HTML pages | The official index exposed 2026 BibTeX, pagination, and authors; all four direct opens returned 403. | Full text, supplement, official code/license, versions, and patient splits were not audited. |
| MICCAI | Q05; 2026 official proceedings directory; PMLR workshop | The 2026 directory was inaccessible; search returned adjacent 2025/2024 studies; PMLR GenST was directly readable. | 2025 hits do not establish 2026 coverage. The main conference and workshops were not fully traversed. |

No login, captcha, or other access restriction was bypassed. No raw data, weights, or paper files were downloaded, and no author code was run. New local files were limited to this audit, its log, and candidate JSON, without a full-paper cache.

## Six bounded registry suggestions

The full schema is in `work/b02_conference_candidates.json`. `unknown` means unaudited in this round. A title does not establish deployment conditions.

| Item | Identity and source | Relation to registry | Task and verification boundary |
|---|---|---|---|
| FEAST | [Official CVF index](https://openaccess.thecvf.com/content/CVPR2026/html/Jeong_FEAST_Fully_Connected_Expressive_Attention_for_Spatial_Transcriptomics_CVPR_2026_paper.html), CVPR 2026, pp. 26793–26802 | Title absent from then-current `studies` | Image-to-spatial-expression candidate. Graph context and negative-attention mechanism require full-text evidence; visualized attention is not directly a biological effect. |
| PixNet / From Spots to Pixels | [Official CVF index](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_From_Spots_to_Pixels_Dense_Spatial_Gene_Expression_Prediction_from_CVPR_2026_paper.html), pp. 19791–19800 | Title absent from then-current `studies` | Dense-expression candidate. Valid spot aggregation does not establish pixel- or cell-resolution validity. |
| CPNN | [Official CVF index](https://openaccess.thecvf.com/content/CVPR2026/html/Nishimura_Cell-Type_Prototype-Informed_Neural_Network_for_Gene_Expression_Estimation_from_Pathology_CVPR_2026_paper.html), pp. 19801–19811 | Title absent from then-current `studies` | Cell-type-prototype competitor. Separate reference provenance, meaning of composition weights, and spot/slide tasks. |
| Adapting a Pre-trained Single-Cell Foundation Model… | [Official CVF index](https://openaccess.thecvf.com/content/CVPR2026/html/Fang_Adapting_a_Pre-trained_Single-Cell_Foundation_Model_to_Spatial_Gene_Expression_CVPR_2026_paper.html), pp. 5720–5729 | Title absent from then-current `studies` | Foundation-model transfer or conditional-generation lead. Added supervision, prior-information budget, and pretraining overlap are unknown. |
| Cross-Modal Knowledge Distillation… | [Official CVPRW/CVMI index](https://openaccess.thecvf.com/content/CVPR2026W/CVMI/html/Hizmi_Cross-Modal_Knowledge_Distillation_from_Spatial_Transcriptomics_to_Histology_CVPRW_2026_paper.html), workshop pp. 6505–6514 | Already in title queue `META0357/0360`; not wholly new | Index abstract points to niche-structure distillation; do not record it as quantitative gene-expression prediction. Link to arXiv:2604.09076 requires author/text comparison. |
| GenST | [PMLR v316/wood26a](https://proceedings.mlr.press/v316/wood26a.html) | Existing `genst_wood`; version evidence only | Official page was directly read. Future date and early version remain unknown; no duplicate study family. |

The four newly listed CVPR titles were absent from the 48 `studies` records consulted and from a targeted search of the 532-item queue. That supports only this file-level increment, not full semantic deduplication across names and preprints. Because direct CVF full-text opens failed, publication status is `official_proceedings_metadata_indexed_direct_page_blocked`, distinct from full-text verification. Method risks in this table are questions for subsequent audit, not observed failures.

## GenST dates and versions

The [PMLR page](https://proceedings.mlr.press/v316/wood26a.html) names Wood, Hu, Rittscher, and Li. BibTeX gives 2026 and 27 Sep, while the footer gives a 05 Jul 2026 compilation date. The page was readable before this round's cutoff, so GenST is a publicly visible lead as of that date; 27 Sep cannot be treated as a publication event that already happened.

An exact-title search located [OpenReview PDF id=LHVSSaCKL6](https://openreview.net/pdf?id=LHVSSaCKL6) and an existing hashed-PDF lead. Search-engine phrases such as “1.1 years ago” or “11 months ago” are not citable posting dates. Forum verification and API 403 prevented retrieval of the original posting date and decision. Matching title and authors do not prove byte-identical PDFs; changes in results, panels, and sample size await version comparison.

## Related leads not deeply examined here

- CVPR 2026 MHAL (spatial-domain clustering), BRGMAR (bulk/ST/pathology joint anomaly regions), and WACV 2026 SENCA-st (region recognition) remain background leads with different targets.
- PMLR v316 MVHybrid and From Gene Expression to Tissue Morphology also display the future 27 Sep date; they remain date-pending rather than confirmed formal publications by cutoff.
- Official targeted results for MICCAI 2025 HISTEX, HAGE, PEKA, cross-section interpolation and zero-shot methods, and a 2024 completion benchmark offer retrospective follow-up routes. None entered the six suggestions as a new 2026 method.

This round does not establish any new task category. Multiple unread methods already rule out treating a small visible increment as saturation. Next obtain candidate full texts/supplements and version metadata, then audit patient/source independence, training-only processing, and input budget. There is no evidence here to declare the main direction superior or discard A1–A3.
