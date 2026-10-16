# S2-omics: histology-guided acquisition and the fixed-query comparison

2026-10-17. Finite primary-source closure for the current sparse-RNA-assisted
query construction. No data, weights, author-model imports or scientific fits.

## Identity and actual reading

Yuan, Jin et al., [Smart spatial omics (S2-omics) optimizes region of interest
selection to capture molecular heterogeneity in diverse tissues](https://www.nature.com/articles/s41556-025-01811-w),
Nature Cell Biology27:2225-2238, published26November2025,
DOI10.1038/s41556-025-01811-w. Preprint10.1101/2025.09.21.677634 belongs to the
same lineage. Reused formal PMC12662399.2 XML, fully extracted it, and reused the
33-page publisher PDF/layout extraction. Root read Methods and relevant workflow/
gastric-cancer results; inspected original PDFpp2-3 and15-17, including score,
prior and broadcast equations. Other clinical applications/supplementary results
were not newly deep-read. The publisher shows an update banner; following it
returned the same page, without a separate accessible correction explanation.
PMC version2 is identified; no assertion of correction-free completeness follows.

The paper identifies softwarev1.0.0. This audit reads that tag's root files at
commit`57206114aa808f851652f5b9388e9e4d13868402`, rather than silently substituting
current HEAD`8b0146a0672edae73395a10f9b77072be4e3e90b`. Seven essential files
(58,455B) were acquired and checked against official Git blob SHA1 plus SHA256.
Five earlier404s caused by using HEAD's nested layout at the tag remain recorded.
The article is CC-BY-NC-ND4.0. The actual software LICENSE permits nonprofit
research use/modification with retained notices and restricts commercial use/
distribution; GitHub's NOASSERTION is not an MIT/open-commercial license.

## Acquisition score and source implementation

Original PDFp16 defines coverage as the square root of valid-superpixel area
divided by selected ROI area; balance as cosine similarity of selected cluster
composition to the uniform cluster vector; and size as
`sigmoid(2*selected_valid_area/all_valid_area)`. Their geometric product uses
equal default exponents. This deliberately values diversity, including rare
morphological clusters, rather than matching whole-slide area proportions.

The static tag audit gives precise implementation boundaries:

- `p6_roi_selection_rectangle.py:118-168` draws candidate centers/rotations,
  ORs their masks, computes cluster counts on that union, and keeps the largest
  score. Lines147-153 divide by nominal summed rectangle area and combine
  size/coverage/balance with normalized weights. Overlap therefore must be
  handled as implemented, not interpreted as additive independent ROI area.
- Lines195-276 alternate a one-ROI extension and a paired extension, retaining
  the previous even selection for the pair search. Lines217/256 use the
  one/two-step score-improvement thresholds. The paper's prose says L-squared
  pair candidates; the inspected function loops `num_samp` times and draws two
  centers per iteration. The caller sets that count to
  `500*ceil(image_area/ROI_area)` at default (lines296/346), not its square.
  A faithful future reproduction must state which version/loop it uses.
- Equal weights agree with the paper. For nondefault weights, code order is
  size/coverage/balance (lines289/153), while the paper's displayed w1/w2/w3
  order is balance/coverage/size. No nondefault reimplementation is run here.
- `p4_get_histology_segmentation.py:117-166` confirms PCA, K-means and
  hierarchical cluster-centroid linkage. The shell pipeline invokes a later
  merge before ROI selection. Exact feature weights/pretraining were not
  downloaded or independently audited.
- `p7_cell_label_broadcasting.py:66-99,133-180` loads target profiled-ROI
  annotations and paired image features, then trains an autoencoder/classifier.
  `s2_label_broadcasting.py:6-18` implements generalized cross-entropy; q=.6
  is set by the caller. This is target-ROI-supervised broadcasting after assay.

Random candidate generation followed by maximum-score selection does not supply
the inclusion probabilities or an unbiased rectifier for a fixed molecular
query. The inspected selector returns chosen ROI geometry and scores, without
an HT/difference estimate of the whole finite query. The source's preference-free
wording about unbiased selection is not a design-unbiasedness theorem. This is
our comparison of the explicit computations, not an author error claim.

## What transfers to the current task

S2-omics is important precedent for H&E-guided measurement design, and its
optional label broadcasting is a strong reminder to compare assisted methods
under their actual target-label access. Its acquisition unit is a physical ROI/
FOV, with dense downstream profiling and diversity/label-transfer criteria.
The current experiment reconstructs one captured-count edge query from all six
genes at B distinct native supports. Physical area, edge count and unique native
endpoints are different budgets. Neither source validates the other budget's
physical purchasing feasibility.

The immediate discriminators remain the packet design versus padded SRS/RB,
each with molecular-only and its own frozen H helper; same-b/same-S ordinary
versus RB; and a direct conditional-query predictor receiving all supplied
H/masks/individual gene counts. S2's score is a potential later acquisition
adaptation, not an already faithful B-support comparator: restricting candidate
sets, introducing randomization and deriving the resulting probabilities would
change its task and require a separate frozen design. It is not necessary to
add an unmatched dense-assay benchmark to the first finite test.

Histological diversity alone need not minimize squared error of a prespecified
rare count-product query. Conversely, a low-risk query estimate need not preserve
all tissue states or produce a whole-slide cell atlas. The six-gene query has no
validated TLS/contact/therapy-response threshold from this reading. The useful
translation is explicit measurement allocation and a molecular-information
budget; any accuracy/cost advantage remains to be measured.

Provenance: `literature/cross_domain_20261016/v005_conditional_allocation/s2omics/`
contains source, search, acquisition and QA ledgers. Originals/full extraction/
code snapshots remain in ignored work. No general literature-completeness claim.
