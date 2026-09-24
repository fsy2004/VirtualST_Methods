# B03: full-text and version audit of five conference leads

**Cutoff 2026-09-18; H-B03-1.** Four keyword queries and 18 direct reads (five initial HTML views, five targeted paragraph views, five complete HTML caches, and three version pages) totaled 22 logged operations in `search_b03_conferences.jsonl`. All five leads advanced from discovery to `full_text_partial`. No code audit, replication, or new study family resulted. The text was the authors' public arXiv version; CVF access restrictions were not bypassed. Exact conference-versus-preprint text/result correspondence remains unchecked.

Initial web views showed only selected windows; complete HTML was then requested for local paragraph review and preservation. Requests are counted separately, without treating a cache hit as a new source. Original web responses, HTML SHA-256, and line-numbered local text remain in `work/b03_conferences/`; full texts were not pushed. New HTML totaled 1,588,944 bytes, below 15 MiB. Total search/text cache size is in this round's verification record.

## Lineage

| Existing study ID | Text read | Timing and boundary |
|---|---|---|
| `FEAST_CVPR_2026` | [arXiv:2603.25247v1](https://arxiv.org/html/2603.25247v1) | 2026-03-26; title and five authors match the CVF index; newer-version history not separately checked. |
| `PIXNET_CVPR_2026` | [arXiv:2503.01347v4](https://arxiv.org/html/2503.01347v4) | [Version page](https://arxiv.org/abs/2503.01347): v1 2025-03-03, v2 08-02, v3 11-24, v4 11-25. This is a 2025 preprint–2026 conference lineage, not a first appearance in 2026. Older full-text differences were not audited. |
| `CPNN_CVPR_2026` | [arXiv:2603.18461v1](https://arxiv.org/html/2603.18461v1) | [Version page](https://arxiv.org/abs/2603.18461): only v1, 2026-03-19; notes CVPR 2026 acceptance; title and five authors match. |
| `SCFM_ADAPTATION_CVPR_2026` | [arXiv:2603.19766v1](https://arxiv.org/html/2603.19766v1) | Method named HINGE; [version page](https://arxiv.org/abs/2603.19766) has only v1, 2026-03-20, and notes CVPR 2026 acceptance. HINGE is not another study. |
| `CROSS_MODAL_DISTILLATION_CVPRW_2026` | [arXiv:2604.09076v1](https://arxiv.org/html/2604.09076v1) | 2026-04-10; title/four authors match and link to `META0357/0360`; newer-version history not separately checked. |

## Original-text facts that change comparison conditions

### HINGE: unseen slides differ from unseen patients

[Appendix A.2](https://arxiv.org/html/2603.19766v1#A1.SS2) defines A1–H1 in HER2ST as eight candidate test slides. In each fold, all other slides, including others from the test patient's tumor, may train the model; 10% of the training pool is held for validation. These are unseen-slide results, not direct evidence for unseen-patient deployment. The performance effect is unquantified, and the design does not invalidate every result.

Favorable counterevidence matters. [§4.1/A.3](https://arxiv.org/html/2603.19766v1#A1.SS3) constructs HMHVGs on training slides and intersects them with the CellFM vocabulary; all-data gene-selection leakage is not established. [§3.2](https://arxiv.org/html/2603.19766v1#S3.SS2) starts inference at an all-masked zero vector conditioned on H&E; subsequent filled values are generated, so “partially observed” alone does not mean test RNA is read. Extra training resources include CellFM, UNI, and CONCH; pretraining overlap is unknown. Main text summarizes three seeds by slide, while Appendix A.6 describes one seed; their correspondence remains open. Kidney has 23 slides/22 people in main text but “23 patient samples” in the appendix; samples are not silently equated with 23 independent patients. [Appendix A.5](https://arxiv.org/html/2603.19766v1#A1.SS5) says MERGE retains SPCS; matching the smoothed target needs code audit.

### CPNN: composition-reference competition with patient-level evaluation

[§3.1](https://arxiv.org/html/2603.18461v1#S3.SS1) constructs cell-type prototypes from scRNA, predicts weights from images, adds cross-modal scale/bias terms and a consistency regularizer with cell2location deconvolution; prototypes may update during supervised fitting. Reference-driven composition constraints therefore have a direct competitor. Independent truth is still needed to interpret predicted weights biologically.

[§4.2](https://arxiv.org/html/2603.18461v1#S4.SS2) explicitly uses patient-level leave-one-out for ST tasks and removes spatial smoothing. CSCC reference is GSE144240; HER2ST/STNet reference is GSE176078; retained genes are 10,118/9,279/7,716 respectively. The text states CSCC scRNA and ST came from the same patients, making per-fold removal of held-out-patient scRNA from the reference a concrete **unknown**, not a proven leak. Three TCGA slide tasks and three ST patch tasks must be reported separately; a TCGA 30-patient validation set cannot be transplanted into an ST claim. Code is linked, but version, license, and per-fold pipeline were not audited.

### FEAST: smoothed targets and interpretation of attention

[§4](https://arxiv.org/html/2603.25247v1#S4) reports ST-Net/HER2ST/SCC at 68/36/12 slides and 23/8/4 patients, 250 high-mean genes, and SPCS-smoothed expression for both training and evaluation. Eight folds are described by slides; patient isolation is unknown. Table 1 baseline numbers are cited from MERGE. FEAST uses UNI2-h; claims of equal splits/preprocessing do not demonstrate equal encoder information or tuning opportunities.

[§3.3 and §4.4](https://arxiv.org/html/2603.25247v1#S3.SS3) form weights from positive-minus-negative attention and display association with tissue morphology and expression patterns. This supports a computational association, not biological inhibition or causal interaction. Orthogonal evidence is needed; ablation gain alone is insufficient. Off-grid spots add image context; this reading did not find a description of pseudo-spots as extra measured RNA.

### PixNet: scale has precedent, but source and estimand need checking

[§§3.3–3.4](https://arxiv.org/html/2503.01347v4#S3.SS3) produce a dense map and sum it over chosen-radius regions under sparse spot-label supervision. [Table 5](https://arxiv.org/html/2503.01347v4#S4.SS2) trains on STNet 100 µm and tests on Visium HD 2/8/16 µm. Cross-scale prediction has prior work, yet dense output alone does not establish cell-level accuracy.

[§4](https://arxiv.org/html/2503.01347v4#S4) lists 68 STNet slides, 36 HER2ST slides, and two HD resources of two slides each. A “brain cancer” dataset name conflicts with a subsequent “Mouse Brain” source description; accession and donor must be checked upstream. The text mentions a UNI2-h pretrained encoder and “entirely from scratch”; this audit does not choose an interpretation. The training boundary for all-data high-mean 250-gene selection, patient grouping, and code remain unresolved. Eq. 9's spatial sum of log-normalized labels requires an estimand check across scales; numerical failure has not been shown.

### Cross-modal distillation: a neighboring cell-niche task

[§§4–5.1](https://arxiv.org/html/2604.09076v1#S4) uses scVI/NOLAN expression-derived niche labels to supervise a UNIv2 student outputting cell-niche logits/labels, not quantitative spot-gene predictions. Each of 16 Xenium datasets is split into **four horizontal bands on the same slide, holding out the second**. There is a crop buffer, within-partition neighborhood, and training-side radius estimate. This is not cross-patient validation. Inference still needs cell positions and image crops; their acquisition and upstream teacher-fitting boundaries were not fully audited.

[§§5.4–5.6](https://arxiv.org/html/2604.09076v1#S5.SS4) primarily evaluate ARI/NMI agreement with a teacher the authors call a gold standard; this project records a model-derived reference. Three datasets also assess agreement with expression-derived cell-type labels, and ovarian data include a pathology-label probe. These are supporting observations, but not automatically expression ground truth in independent patients. [§7](https://arxiv.org/html/2604.09076v1#S7) acknowledges that a new tissue needs paired bridge data. Baselines lack RNA supervision, so the first comparison is the value of added molecular supervision.

## Consequences and open work

Training on other slides from the test patient supports studying mismatch between deployment target and evaluation isolation, with actual effect still requiring real-data measurement. CPNN's patient LOOCV is important counterevidence against claiming the whole field lacks patient-level evaluation. Composition/reference and cross-scale candidates must face CPNN and PixNet; precedent neither eliminates them nor allows renaming as novelty. Record FEAST's smoothed target, HINGE's panel/generative resources, CPNN's reference patients, and distillation's supervision strength rather than ranking PCCs across tasks.

Unfinished are final conference-versus-preprint differences for five studies; PixNet v1–v4 result changes; all code, weights, licenses, and pretraining overlap; reference-patient isolation; HD provenance; and independent replication. No direction winner or search saturation follows. Structured suggestions in `work/b03_conference_updates.json` should update the five existing entries after lead-agent review, not add five study families. Original-text observations and project inferences are separated; all independent empirical status is `not_performed`.
