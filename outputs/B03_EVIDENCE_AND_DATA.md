# B03: primary evidence and the first real-data intake

> Historical English reconstruction of the 2026-09-18 B03 snapshot. The rewrite does not rerun intake or a predictor and does not make a mainline decision.

Stage 1 continued with A1–A3 frozen. B03 partially audited five conference papers, checked 51 existing forward-citation index entries one by one, mapped HER2ST to HEST source records, and checked B1's real input structure. No expression-prediction model was trained.

## Evidence relevant to the research choice

| Observation | Design implication | Unsupported leap |
|---|---|---|
| HINGE's HER2ST test section belonged to a patient with other sections in training; CPNN explicitly used patient-level leave-one-out. | Separate unseen-section from unseen-patient claims and match the deployment task in comparisons. | HINGE's entire paper is invalid, CPNN has no reference overlap, or no method in the field has patient validation. |
| FEAST's target was SPCS-smoothed; CPNN used scRNA/prototype supervision. | Register estimand and added supervision separately; do not rank directly by PCC. | Smoothing or references alone make a method invalid. |
| MISO gave a conditional Poisson noise bound; DeepPathway had a specific hypoxia/PIMO reference. | Information limits, pathway targets, and orthogonal evidence had prior competitors, requiring an explicit residual mechanism gap. | This project first introduced those topics, or their evidence covers every patient/use. |
| The 51 forward-index entries included the seed and three version relationships. | Preserve all entries and distinguish 50 nonseed entries, 47 provisional families, and seven verified original-version citations. | Fifty-one independent forward papers, or a complete citation universe. |

Primary anchors: [HINGE Appendix A.2](https://arxiv.org/html/2603.19766v1#A1.SS2), [CPNN §4.2](https://arxiv.org/html/2603.18461v1#S4.SS2), [FEAST §4](https://arxiv.org/html/2603.25247v1#S4), [MISO](https://www.nature.com/articles/s41467-025-66691-y), and [published DeepPathway](https://doi.org/10.1093/bioinformatics/btag643). These were primary-text and static audits, not independent replication of performance.

## Provenance and actual G0 result

Correcting B02: 85df7411b987a7dec3feff9718b869a7a82091ec is the source commit; a7d6df2e392afde7357f2f9697b2748e95a3fb33 is its tree. Preserve B02's history but use the corrected inventory. [Fixed commit API](https://api.github.com/repos/almaan/her2st/git/commits/85df7411b987a7dec3feff9718b869a7a82091ec).

The fixed HEST metadata mapped all 36 HER2ST sections to SPA119–154, still from the same eight patients; B1 corresponds to SPA148. These are not two independent cohorts. This mapping alone does not prove a foundation model trained on them. [HEST fixed metadata blob](https://api.github.com/repos/mahmoodlab/HEST/git/blobs/c4348a7787c030e403bebd73639892305b61970d).

After registration, G0 obtained three B1 components totaling 5,518,772 bytes, under the 8 MiB ceiling. They were publisher-provided analysis files without a new account or terms workflow. Independent redistribution permission for the GitHub components remained unknown; Zenodo's CC license could not be transferred automatically. Raw files stayed local and Git ignored.

| Check | Actual result |
|---|---|
| Count matrix | 295 spots × 15,109 genes; finite nonnegative integer counts. |
| Spot and coordinate | 295 unique IDs, all matched, no rounding collision or duplicate pixel center. |
| Image | 9260 × 9912 RGB JPEG, fully decoded; all coordinates inside image. |
| Integrity | Three files' sizes, Git blobs, and SHA-256 matched the fixed inventory and receipt. |
| Special inputs | 457 all-zero genes, zero zero-library spots; recorded without gene removal or normalization. |
| Independent check | Another agent avoided the lead audit function and passed 23 checks using pandas, PIL, and hashlib. |

Pillow's default large-image warning was retained as emitted; its safety threshold was not altered and decoding completed. In-bounds coordinates, matched IDs, and two structural audits do not prove tissue registration, biological truth, or method validity. The [G0 contract result](https://github.com/fsy2004/VirtualST_Methods/blob/main/experiments/B03_G0_B1/contract_result.json) and [independent check](https://github.com/fsy2004/VirtualST_Methods/blob/main/outputs/b03_data_independent_check.json) give actual output. The same experiment directory holds fixed inventory, execution time, code/protocol hashes, and the original protocol snapshot. Raw inputs were not uploaded.

## Protocol, checks, and open work

The G1 eight-patient draft acquired four B03 review fixes: MAE median constant, patient-weighted ridge objective, computable local spatial contrast, and whole-vector pairing permutation. It still lacked descriptor list, physical scale, and a real run budget; it had not run or fully frozen. One G0 slide could not replace leave-patient-out validation or advance N1 automatically. [Revised draft](https://github.com/fsy2004/VirtualST_Methods/blob/main/protocols/development_defect_check.md).

The intake implementation first reproduced exact-integer and duplicate-pixel gaps with failing tests, then repaired them. Eleven intake tests and eight metadata tests passed. The previous 28-file/three-core-hash check, 51 source-record bindings, and three raw-component hashes passed. These checks support computational behavior and record integrity, not scientific efficacy.

The registry reached 61 entries, with 29 partial main-text and five partial static implementation audits, which overlap. Eight new registry entries came from already discovered leads, not eight newly found papers. B03 used eight keywords and 53 direct reads, including three data reads; cumulative operations reached 266. Search was still open. EPS full text, final conference-version changes, per-fold reference isolation, and encoder pretraining overlap remained to inspect.

Next proposed work was visual image-coordinate checking, a fixed eight-patient first-section inventory and scale audit, then closure of G1's remaining rules and budget before patient-level development assessment; alongside CPNN reference-boundary, MISO condition, and EPS full-text review. The final mainline still awaited the user's evidence-based choice; no winner had been established.

Related records: [PLAN](https://github.com/fsy2004/VirtualST_Methods/blob/main/PLAN.md), [candidates](https://github.com/fsy2004/VirtualST_Methods/blob/main/literature/candidates.md), [conference audit](https://github.com/fsy2004/VirtualST_Methods/blob/main/literature/b03_conferences.md), [citation audit](https://github.com/fsy2004/VirtualST_Methods/blob/main/literature/b03_citations.md), [provenance mapping](https://github.com/fsy2004/VirtualST_Methods/blob/main/literature/b03_data_provenance.md).