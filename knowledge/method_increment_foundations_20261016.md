# What constituted a useful increment in three foundational methods

2026-10-16. Primary-source targeted reading under the user's request to learn
from actual methodological gains. Original Geneformer (2023), CellOracle (2023)
and scTenifoldKnk (2022) are examined; no whole-paper-completeness, reproduction,
new scientific fit, or universal percentage threshold is claimed. The exact
source/read/acquisition ledger is
`literature/method_increment_20261016/foundations_sources.jsonl`.

## Quantitative evidence, with its actual comparison

| Method and task | Actual result and named comparator | Absolute/relative increment; evaluation unit and information |
|---|---|---|
| **Geneformer:** dosage-sensitive versus insensitive transcription factors | Fig.2a: AUROC **0.91**, versus best conventional comparator **SVM-r 0.75**; RF-r 0.72; same-architecture unpretrained 6-layer model 0.41. | **+0.16 AUROC; +21.3% relative AUROC** versus SVM-r, our calculation. Fivefold held-out **gene labels**, using 10,000 task-specific cells; **29.9M additional RNA transcriptomes** supplied pretraining. This is not a patient-level accuracy comparison. [Original Results and Fig.2](https://pmc.ncbi.nlm.nih.gov/articles/PMC10949956), [inspected original Fig.2a](https://cdn.ncbi.nlm.nih.gov/pmc/blobs/60a6/10949956/e21b7056165e/nihms-1971443-f0002.jpg). |
| **CellOracle:** GRN-edge recovery against ChIP-seq reference | Extended Data Fig.2a, Kidney_0: scATAC-prior model **0.811**, SCENIC **0.592**. Lung_3: **0.899 versus 0.888**. Promoter-only Heart_0 instead loses: **0.742 versus SCENIC 0.779**. | Respectively **+0.219 / +37.0%** and **+0.011 / +1.24% relative AUROC**. Across all 13 rows, gains over each row's best of SCENIC/GENIE3/WGCNA/DCOL span **0.011–0.219**, median **0.063** (our unweighted calculation). Conditions span five tissues; these are not 13 independent patients. [Extended Data Fig.2a](https://www.nature.com/articles/s41586-022-05688-9/figures/7). |
| **scTenifoldKnk:** WT-only virtual knockout and functional recovery | Nkx2-1 example: **171** significant DR genes from **8,647 genes × 2,312 WT cells**, including **25/38 AT2 markers** and 7/32 AT1 markers. Published computational rate: approximately **1 minute/gene after GRN construction**. | **65.8% AT2 marker recovery**, our calculation, is not overall prediction accuracy or improvement over another method. Original Results do **not** provide a matched accuracy-percentage gain over scGen/CellOracle; those comparisons concern required inputs. [Results 3.1/Fig.3A and Result6](https://pmc.ncbi.nlm.nih.gov/articles/PMC9058914/). |

Relative AUROC change means `(method-baseline)/baseline`; it is neither accuracy
gain nor classification-error reduction. CellOracle's range is transcribed from
the original heatmap and paired by condition, not derived by subtracting endpoints
of unrelated reported ranges.

## WHY / HOW / WHAT to learn

**Geneformer — change the information learned before the small task.** WHY:
limited labeled examples constrain learning biological relationships. HOW:
masked-gene pretraining followed by contextual gene classification. WHAT: the
comparison above combines a new learning strategy with substantially more
unlabeled information. The dosage task freezes four layers and uses one epoch;
conventional baselines use mostly default settings (RF depth2). Fig.2a labels its
uncertainties as standard error, whereas main/supplementary Methods call them
standard deviation; the table therefore reports means only. These details are
in original fine-tuning Methods, Supplementary Methods PDF p6, and Supplementary
Table2, row2a. No donor-transfer inference follows from gene-label CV.

*VirtualST construction lesson (ours):* move learning of the molecular state space
to available public RNA and learn the H&E-to-state mapping from paired samples,
with an assay-specific captured-count decoder. The useful large increment would
be obtaining a biological query or a target prediction quality with materially
fewer paired patients. Compare complete learning curves against the same image
encoder and strong direct decoder, charging external pretraining and checking
source overlap. Replacing one small head does not transfer this mechanism.

**CellOracle — make the fitted object answer a new, testable biological question.**
WHY: a static GRN does not specify a context-dependent perturbation response.
HOW: prior-restricted regression, finite signal propagation and state-transition
projection. WHAT: scATAC/motif information contributes to the benchmark advantage;
it is not input-matched algorithm isolation. More fundamentally, a predicted
previously unreported noto phenotype was experimentally observed: prechordal plate
abundance **+38.6% versus control** (Sec6/Fig.4c). This is a phenotype effect, not
an accuracy gain. The inference uses observed RNA and regulatory priors; it is
not an H&E-only model. Sparse or absent states restrict possible predictions.

*VirtualST construction lesson (ours):* define one regional program-state question
that a gene-wise mean map cannot reliably answer, then build its H&E-only
inference operation into the estimator. Use fixed image-defined regions and
predeclared molecular programs; verify the answers against existing held-out
paired counts and a strong context-aware query baseline. The increment must
change the supported decision or recover a previously inaccessible state, with
substantial task-level effect. Model edits remain predictive sensitivity unless
independent intervention evidence exists; new wet-lab work is not assumed.

**scTenifoldKnk — new operation with a smaller required information budget.** WHY:
systematic physical knockout experiments are expensive. HOW: construct a WT GRN,
delete outgoing network edges and compare network embeddings. WHAT: the work
checks three real-KO systems using WT inputs; functional validation also uses
marker, KEGG/GO, STRING and phenotype annotations. Result6/Fig.6/Supplementary
Fig.S6 compare perturbation-profile embeddings with expression- and edge-profile
embeddings across **303 KEGG pathways**, but no common scalar accuracy uplift is
reported. Displayed function groups were selected for phenotype relevance.
DR predictions are not absolute KO-expression predictions.

*VirtualST construction lesson (ours):* require an operation-specific benchmark
and information-matched negative controls, rather than accepting a visually
plausible molecular map. For a proposed program-state query, test specificity
against programs matched for expression and variance, following the paper's
Cftr-versus-five-matched-genes control (Result4.1/Supplementary Fig.S2). Existing
public molecular references can support this validation; their availability does
not authorize a biological knockout claim from H&E.

## Implication and scope boundary

The examples contain a substantial task-specific prediction gain, modest gains
in some benchmark conditions, and new capabilities validated through distinct
evidence. The transferable template is **important question → changed executable
object/learning information → matched comparison → biological or decision-level
validation**, not a field-wide 5% rule or three add-on modules to stack.

Current-version check: the original DOI records were queried on this date;
Crossref returned no `update-to` entries, and targeted correction searches did
not retrieve a correction for these three papers. This is a bounded check, not
proof that no correction exists. Later Geneformer models/papers exist, including
the separate [2026 scaling/quantization article](https://pmc.ncbi.nlm.nih.gov/articles/PMC13215881/);
its results are not substituted for the original model here. Actual new reading
covers the cited Results/figure captions and selected Methods/supplements, not
every figure, supplementary table, code dependency or later validation study.
