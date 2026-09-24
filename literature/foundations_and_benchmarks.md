# Foundational methods, competitors, and benchmarks: open first-round audit

**Search/access date 2026-09-18.** This supports PLAN stage-1 task classification S1 and candidate-defect review S2. The round used the deep-research skill, 18 targeted web queries, and original-site reading, entering 14 studies in `work/studies_foundations.json`. It was neither a complete systematic search nor an evidence freeze. No method was trained or reproduced and no data/weights downloaded; empirical results remain author reports. Merged web responses are logged as visible batch results, distinct from unknown per-query and per-database totals.

## Findings that directly affect this project

### Benchmarks require their own audit

[Wang et al., Nature Communications 2025](https://www.nature.com/articles/s41467-025-56618-y) compared 11 methods over five SRT datasets and several uses. Its method inclusion ended in January 2024 and excluded methods then difficult to run, including BLEEP. It cannot define the full 2026 competitor set or final ranking.

| Text anchor | Confirmed detail | Project implication and missing evidence |
|---|---|---|
| Methods, “Gene expression prediction,” paragraph 4, original HTML L310 | Default charts choose the best test-performing model among four folds and explicitly say “using the test set.” | Test outcomes enter result selection; recompute across all folds. The numerical effect on any result is unknown. |
| Methods, “Datasets and pre-processing,” and later gene-expression prediction | HVG/prevalence references all tissue sections; HSG uses sparsity in both training and test sets. | Distinguish training-only panels, post hoc evaluation subsets, and test-informed target selection. |
| Same section, paragraphs 1–3 | HER2+/cSCC sections from a patient are grouped; a kidney slide is divided into four quadrants. | The former protects patient isolation. The latter is within-slide prediction, not four independent patients. |
| Results, “Spatial resolutions and gene matrix sparsity influence methods’ performance,” with main-text description of Supplementary Figs. 7–13 | Authors observed some near-constant Visium predictions and decreases across subtypes/resolutions. | Leads for replication, not isolated proof that platform sparsity caused the loss or that every spatial model fails. |

The paper also reports different rankings across uses (early Results, Fig. 2); endpoints should follow our chosen estimand. This audit does not negate the benchmark. It tells us what can be reused and what needs redesign. The article points to [HEtoSGEBench](https://github.com/SydneyBioX/HEtoSGEBench); code was not run in this round.

### BLEEP's held-out slide is not proven strict out-of-patient transfer

[BLEEP](https://proceedings.neurips.cc/paper_files/paper/2023/file/df656d6ed77b565e8dcdfbf568aead0a-Paper-Conference.pdf) §3.1, PDF pp. 3–4, takes the union of top-1000 HVGs over four serial liver sections and applies Harmony before holding out slice #3. The read description did not establish donor mapping. §3 and Fig. 1 require an expression reference library at inference.

These are D1 documentation facts. Whether they bias results, and whether strict cross-fitting changes advantage, requires reruns. Compare the published and training-only protocols while logging donor independence, reference absence, and registration error separately. Preserved expression variability is not patient-conditional distribution calibration.

### HEST versions and gene selection are separate boundaries

[HEST's 2024 paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/60a899cc31f763be0bde781a75e04458-Paper-Datasets_and_Benchmarks_Track.pdf) §§5.1–5.2 groups by patient and evaluates top-50 normalized-variance genes whose selection description uses all samples. PCA/ridge are important cheap baselines. A patient-protective split does not settle a possibly test-informed panel.

The [official README](https://github.com/mahmoodlab/HEST) then reported 1,276 paired samples versus 1,229 in the published paper. README v1.2.0/v1.3.0 updates and the leaderboard dated 03.04.26 are resource versions, not new studies. License declaration is CC BY-NC-SA 4.0, with upstream sources still requiring review. The repository warns that the complete resource exceeds 2 TB; nothing was downloaded. Paper §3.4 describes formatting/quality issues in public registration metadata and its re-registration; that is an audit entry, not a project-measured registration-error magnitude.

## Match tasks and information budgets before comparison

| Category | Example sources in this round | Minimum comparison contract |
|---|---|---|
| H&E → spot point prediction at measured capture scale | [ST-Net](https://www.nature.com/articles/s41551-020-0578-x), [Hist2ST](https://pubmed.ncbi.nlm.nih.gov/35849101/) | Fix patients, image scale, gene panel, pretraining resources, fitting boundary. |
| Image query with expression-reference reconstruction | BLEEP; [OmiCLIP/Loki PredEx](https://www.nature.com/articles/s41592-025-02707-1), Results “Loki PredEx” | Register reference availability/source/gene coverage/test overlap separately. |
| Zero-RNA prediction versus target-RNA-prompted completion | [STPath](https://www.nature.com/articles/s41746-025-02020-3), Fig. 2e–g | Separate 0% and 5–20% prompted spots; gains with prompting are not H&E-only gains. |
| Conditional expression generation | [Stem](https://arxiv.org/abs/2501.15598), [STFlow](https://proceedings.mlr.press/v267/huang25t.html) | Generation/variation preservation has precedent; test sample realism, point accuracy, and coverage separately. |
| Completion followed by image-prediction learning | [SpaRED/SpaCKLE preprint](https://arxiv.org/abs/2407.13027) | Separate completion-fit boundary, observed versus imputed values, and measured truth versus model target. |
| Dense/super-resolution extension | [HisToGene](https://www.biorxiv.org/content/10.1101/2021.11.28.470212v1) | Denser coordinates do not create higher verified biological resolution; assess matched-scale or orthogonal truth. |
| Bulk-supervised spatialization | [HE2RNA](https://pubmed.ncbi.nlm.nih.gov/32747659/) | Bulk prediction and selected CD3/CD20 checks do not validate whole-gene spot expression. |
| Registration, tissue annotation, composition | Other OmiCLIP/Loki modules | Inputs/truth differ; do not sum all validation datasets as spot-expression evidence. |

The original ST-Net Results (author PDF pp. 1–2) used leave-one-patient-out across 23 patients and evaluated two slides from one external breast sample. This refutes a blanket claim that all early methods used random slide splits; two external slides still constitute one patient. The authors' observations about expression noise and smoothing motivate measurement audit, not proof smoothed values are closer to biological truth.

STPath describes deduplication by origin between HEST and STimage-1K4M and exclusion of downstream sets (Results, “A foundation model for ST-pathology”). Treat this as a protective step to check independently, not as proven overlap. Its HEST evaluation uses one non-fine-tuned unified model, not numbers directly interchangeable with HEST's task-trained leaderboard. Authors acknowledge limited performance in organs including CCRCC; attributing it to data shortage remains their explanation.

## Defect ledger at this evidence level

| Candidate issue | Current evidence | Contrary or alternative explanation | Next result that would change judgment |
|---|---|---|---|
| Protocol can create apparent gains | D1 text describes test-based selection and all-data processing; numerical bias unknown. | Some steps may use a prespecified panel or an explicit transductive estimand. | Published versus strict patient/training-only protocol with other factors held constant. |
| Cross-platform/sparsity convergence or generalization loss | D1 observations from 2025 benchmark. | Implementation, loss scale, gene selection, and newer foundation models may explain or improve it. | Small provenance-clear development patients; rerun multiple methods at equal information. |
| Reference coverage | D0 theoretical concern plus D1 task contract for reference use. | Good reference transfer may suffice; a retrieval method is not automatically deficient. | Prespecified reference-absence/mismatch perturbations and reference-free statistical baselines. |
| Visible composition versus hidden state | D0 search hypothesis. | Cell/multi-omics methods may address it; no adequate independent experiment found in this round. | Define state and annotation provenance, then search and inspect real patient cases. |
| Rare/low-expression information | D1 benchmark author report with noisy measurement. | Technical zeros, depth, and panel rules can cause difficulty. | Stratify measurement reliability and count noise before blaming invisible morphology. |
| Trustworthiness of uncertainty/generation | D0 project calibration audit incomplete; distributional/generative losses have precedents. | STimage/generative models may have relevant tests. | Read 2026 STimage and full Stem/STFlow calibration endpoints; do not say nobody has studied it. |

This round has no D3 result. D1 comes from method/benchmark authors; shared public cohorts have not been deduplicated sufficiently to claim D2 independent support. It neither recommends one mainline nor rejects frozen A1–A3.

## Versions, names, and coverage gaps

- HisToGene's 2021 bioRxiv and later mentions belong to one method; formal publication status was pending. THItoGene has issue year 2024 but online-first timing remained unchecked.
- BLEEP is NeurIPS 2023, not the 2024 date in a secondary reference.
- SpaRED arXiv v1/v2 were checked; its 2025 `10.1016/j.media.2025.103754` changed title and author order and remains `possible_same_study` pending original-site lineage.
- STPath and STFlow share related authors but are distinct tasks/papers.
- STimage predictor (early bioRxiv `10.1101/2023.05.14.540710`, 2026 Nat Commun `10.1038/s41467-026-68487-0`) is distinct from the `stImage` R package and STimage-1K4M dataset. The 2026 predictor was assigned to lead/2026-search review.
- CAMEO was located only at [OpenReview G85Ie5bgji](https://openreview.net/forum?id=G85Ie5bgji) and the [official CAMEO-Breast dataset card](https://huggingface.co/datasets/theislab/CAMEO-Breast). Access blocked its body/status; it was not confirmed as an expression-prediction competitor or placed in the performance table.
- DeepSpaCE, EGNv1/v2, TRIPLEX, SEPAL, mclSTExp, iStar/XFuse, STAGE, SCHAF, and cell methods still needed first-party full-text/supplement/implementation audits. Secondary architecture descriptions were not promoted to verified facts.
- A 2026 Bioinformatics Advances assessment (`10.1093/bioadv/vbag202`), GenST/PMLR316, and incidental H2O, TissueFormer, Morpho-FM leads were passed to the lead/2026-search agents without treating snippet performance as evidence.

Backward seeds were Wang2025 References 8–20 and 33–45; BLEEP §2/references; HEST references/Appendix; STPath References 17–30; and OmiCLIP References 59–62. They located some methods but were not all screened. Forward-index tracing remained incomplete; targeted similar search results are not completed citation tracking. Next read official supplements and split/panel/model-selection code, reconcile version lineage and accession–patient crosswalks, then use minimal real development data to test a defect. No serial incremental rounds or saturation assessment yet existed. Access/size limits and exact queries are in `literature/search_foundations.jsonl`.
