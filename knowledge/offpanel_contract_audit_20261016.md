# Off-panel information-contract audit

2026-10-16, selected primary-source reading; V008 owner
`01a1454f-b5ba-70f3-9614-95c1c0d8e0bc`. This independent note owns only this
file and `literature/method_increment_20261016/offpanel_contract_sources.jsonl`.
No model/data code was executed, no scientific arrays read, and no fit, install,
data/weight download, server or Git mutation occurred. Search stopped at the
root's coordination instruction; remaining gaps below are deliberately retained.

## Decisive reconciliation

GeneQuery already reports genes excluded from paired training. RedeHist already
provides an image-conditioned, reference-covered whole-transcriptome readout.
GenST supplies an H-only molecular-decoder precedent but the inspected experiment
uses a fixed supervised output panel. PERSIST supplies reference-based panel
selection and completion from **measured selected RNA**, not an image predictor.
These are different contracts; none can be collapsed into a single “unseen-gene”
label. The current proposed `B beta(H)` is not distinguished merely by linear
reference mixing or H-only output expansion.

| Method/version | Paired supervision and output | What off-panel means | Deployment information |
|---|---|---|---|
| GeneQuery, arXiv2411.18391v1 (2024-11-27) | Image/gene-text to normalized expression with MSE. Spot-aware Table 3 uses 20/40/60% seen genes. | Remaining genes have no paired training labels in the stated experiment; gene descriptions remain available. Not genes absent from every biological information source. | Images plus gene metadata; no target RNA in the prediction equations. |
| RedeHist, bioRxiv2024.06.17.599464v1; author code `6649dc3` | Observed ST/reference intersection trains image-derived reference-cell weights; imaging ST is cell-level, sequencing ST sums nuclei within spots. | Genes outside the training intersection can be obtained from the full scRNA reference using the learned weights. This is reference completion. | Image, image-derived nuclei masks, fitted model and RNA reference. Inspected numerical readout zeroes target expression; full example still reads ST metadata to establish the intersection. |
| GenST, PMLR316:52-65 (2026) | Paired images and cohort panel RNA train both branches and cross-reconstruction. Panel sizes 4,267–13,923. | Inspected Methods/Table 2 hold out slides, not gene labels. No off-panel evaluation was located in the selected read. | Image encoder coefficients, fitted gene codebook and nonlinear decoder; no target RNA or retrieval in the stated forward path. |
| PERSIST, Nature Communications14:2091 (2023) | scRNA reference selects genes to reconstruct full reference expression, or a chosen supervised target. | Unmeasured FISH genes may be inferred from measured selected-gene values; targets were observed during reference model training. | Selected-gene RNA (binarized for transfer) and reference-trained predictor. H&E is not an input in the inspected method. |

## Evidence and consequential limits

**GeneQuery.** Cached original pp3–9 were reread, particularly Methods3.1–3.2,
setup4.1 and unseen-gene4.4/Table3. The paper uses ClinicalBERT gene metadata and
shared image/text fusion. Table3 HER2+ unseen ALL PCC is .051/.057/.049 at
20/40/60% seen genes; those author results are not a matched-reference comparison.
The paper does not fully specify the random gene-ID partition/checkpoint protocol.
Panel filtering uses cohort-wide expression and is not demonstrated train-only.
The renamed BIBM2025 body remains unread; arXiv has only v1 in the live listing.
[Original](https://arxiv.org/abs/2411.18391).

Current author code is a later snapshot, `7d61d38497316cce384fc11cdf7158cea752d413`
(2026-05-15). `wsi-aware/src/dataset_her2.py:52–54,186` hardcodes the first314
genes of a785-gene panel for every constructed slide dataset, including test;
it is not a verified implementation of Table3's complementary unseen evaluation.
Lines202–251 split slides, form an unused validation subset, and return the test
dataset as both evaluation/test. `models.py:109–123` computes `pred` from images,
text and mask, using expression only for loss. This supports a target-RNA-free
prediction graph, while the dataset object loads RNA for assessment. It does
not audit all processed inputs or reproduce the paper. [Pinned dataset](https://github.com/xy-always/GeneQuery/blob/7d61d38497316cce384fc11cdf7158cea752d413/wsi-aware/src/dataset_her2.py),
[pinned model](https://github.com/xy-always/GeneQuery/blob/7d61d38497316cce384fc11cdf7158cea752d413/wsi-aware/src/models.py).

**RedeHist.** Original indexed Methods/model-overview/architecture and imaging-ST
sections were read; direct full-page fetch returned403, equations embedded as
images were not recovered. The paper describes image/nucleus features attending
to scRNA profiles, predicted expression as reference mixing, and imputation of
undetected Xenium genes. This is substantive prior art, but the selected text
does not establish a strict independently held-out gene-panel quantitative test.
[Primary preprint](https://www.biorxiv.org/content/10.1101/2024.06.17.599464v1.full).

Author code `6649dc300b46a9b0b7ba43cd70157d293ce92306` (2024-06-17) was read
directly, without executing it. `RedeHist.py:124–134,246–247,270–293,319–345`
retains normalized reference RNA, permits learned elementwise reference adjustment,
and trains abundance/reference similarity losses. Importantly,
`prediction.py:28–31,47–56,91–108` constructs zero `model.exp`, obtains weights
from the image/mask and model reference, then multiplies them by the **full
unadjusted reference**, rescaled by totals over the training intersection.
Thus numerical target RNA does not drive that readout; full reference expression
does. `example_predict_ImagingBased.py:40–53` still loads ST, forms gene-ID
intersection and initializes from `sc_data_use`. This is an inference-graph
finding, not a claim that the complete shipped workflow has already been audited
as target-RNA-independent. Training example67–70 uses all cells for training and
an overlapping5000-cell validation set; it does not reproduce an independent
test claim. [Pinned prediction](https://github.com/Roshan1992/RedeHist/blob/6649dc300b46a9b0b7ba43cd70157d293ce92306/RedeHist/prediction.py),
[pinned model](https://github.com/Roshan1992/RedeHist/blob/6649dc300b46a9b0b7ba43cd70157d293ce92306/RedeHist/RedeHist.py),
[prediction example](https://github.com/Roshan1992/RedeHist/blob/6649dc300b46a9b0b7ba43cd70157d293ce92306/example_predict_ImagingBased.py).

**GenST.** Cached original Methods3.1–3.2.3, inference, preprocessing and Table2
were reread; live PMLR metadata confirms the version. Its gene codebook operates
in latent space: `xhat_g=D_g(B_g c_i)`, not necessarily a linear expression map.
Paired cross-reconstruction directly supervises output genes; there is no separate
unpaired-reference-only training stage in these Methods. The cohort-wide union
panel and random70/10/20 slide split do not demonstrate strict paired-label-free
query training. Prior code observations in the existing ledger were not promoted
to a fresh code read here. [Primary](https://proceedings.mlr.press/v316/wood26a.html).

**PERSIST.** Original indexed Results/Methods sections on selection, robust
transfer, training and supervised objectives were read. The selector learns
Concrete masks from reference cells with a hurdle reconstruction loss; binarized
inputs support scRNA-to-FISH transfer. Five trials and best validation panel are
reported. The target can change, so “task-aware selection” alone is established
prior art. Live repository metadata/README only were checked, not its training
code or notebooks. [Primary full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC10097645/),
[author repository](https://github.com/iancovert/persist).

## What the proposed estimator must change and compare

The proposed fixed positive count map plus anchor-only image learning changes
the **training constraint and query-design objective**: learn `B` solely from
legal unpaired RNA, withhold fixed `Q` from every paired-label operation, fit
`B_A beta_theta(H)` on selected anchors, and select anchors using provisional
image-conditional mean states. The row-space condition
`ker(B_A) subset ker(B_Q)` and conditioning diagnostic make the supported query
explicit. These are mathematical design properties; no superiority, priority or
empirical identifiability follows from this source audit. RedeHist already has
the broad `reference x image-derived weights` operation. GenST already shares
image/gene coefficients. PERSIST already changes selection to a chosen target.

The strongest *specified same-information* comparisons are therefore:

1. A RedeHist-style direct reference-mixture image predictor, using the same
   permitted reference, anchor labels, H features, support and fitting budget;
   assess spot means before assigning any unsupported single-cell claim.
2. PERSIST/reference-only panels followed by the **same final** image predictor
   and readout, charging selector trials and reference fitting. This isolates
   image-conditional acquisition from decoder/capacity differences.
3. Image prediction of anchors followed by same-reference linear regression or
   NNLS completion, plus a reference-only constant. Under exact row-space support,
   a linear anchor-to-query map already exists; parameterization alone is not a
   guaranteed different population mean.
4. GeneQuery under the identical paired gene split. Its original text-only
   side-information is a different budget; a reference-informed shared gene-query
   variant using the same `B` rows is a strong constructed control, not an
   attributed original GeneQuery experiment. The full-paired128-gene model is a
   richer-information reference, not the primary equal-information competitor.

Fixed query identities, outer source/patient boundaries, all-label selection
exposure, assay normalization and reference ancestry must be retained. No claim
that the 32-to128 ambition saves fourfold laboratory cost is supported. A useful
gain over these controls could be a substantial improvement of established
reference-assisted off-panel inference; existing methods do not veto that goal.

## Read-depth and handoff boundary

This is a targeted contract audit, not a systematic novelty search, full-paper
review or reproduction. Exact source locations, cache hashes, pinned commits,
access failures and search queries are in the paired JSONL. Outstanding: formal
BIBM body/version diff, exact GeneQuery unseen IDs/checkpoint exposure, complete
RedeHist preprocessing/independent split and quantitative off-panel validation,
GenST later-version diff, PERSIST full code/supplement. No global state/index was
changed. Writer stops after the two owned files are verified for handoff.
