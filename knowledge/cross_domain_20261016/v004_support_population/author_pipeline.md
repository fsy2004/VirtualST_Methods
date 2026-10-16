# HER2ST author pipeline: selection, analysis QC and export-stage boundaries

2026-10-17. Source/metadata-only v004 audit. No numeric expression, embedding or
image payload was read; no author analysis code was executed. All v001/v002/v003
files remain frozen. Source identities and the single small Rmd acquisition are
in `literature/cross_domain_20261016/v004_support_population/author/`.

**Result:** describe prediction as **H&E-only conditional on the supplied retained
native catalogue**. The inspected sources do not prove that the actual supplied
catalogue was selected exclusively from H&E, nor that the current count-file rows
are the output of the paper's analysis-QC rule. An RNA-dependent analysis filter
is documented, but its existence cannot be projected backward onto every released
file or forward onto the encoder catalogue.

## Source identity and bounded reading

The fixed author repository is `almaan/her2st` at
`85df7411b987a7dec3feff9718b869a7a82091ec`. Its cached tree has476entries and
`truncated=false`; the two2026-09-30 cohort manifests identify that same source.
Only scientific portions of the existing **redacted** README were used. The
unredacted original README was not acquired; archive-unlock text is not reproduced.
Local README bytes intentionally differ from the repository blob.

The only newly acquired code is
[scripts/Seurat_analysis_HER2_BC_samples.Rmd](https://github.com/almaan/her2st/blob/85df7411b987a7dec3feff9718b869a7a82091ec/scripts/Seurat_analysis_HER2_BC_samples.Rmd),
23,030bytes, Git blob`e62cca4adb6d0538c7e4b5618b9215d63726ff99`,
SHA256`29f437d7050d9a46b0188c957bd5a73d1f83df925aa1ee1ebb46d9489d70b057`.
The downloaded bytes were checked against the blob identity. The full file was
searched for export calls; data loading/QC and relevant downstream feature
selection were read. No Rmd execution or STutility invocation occurred.

Original paper: Andersson et al., *Spatial deconvolution of HER2-positive breast
cancer delineates tumor-associated cell type interactions*, Nature Communications
12:6012(2021), [DOI10.1038/s41467-021-26271-2](https://doi.org/10.1038/s41467-021-26271-2),
PMC8516894. Cached JATS SHA256
`0cb0892535b4f426c8622a3e8c7a2b8813351765ec8ca75ff15c5b8f56d14110`.
Selected original Methods/availability passages were reread, with an independent
read-only delegate checking the same JATS. The article carries CC-BY4.0; this does
not automatically settle separate GitHub-file rights. No additional paper or
data archive was acquired.

## The stages that can actually be established

| Stage | Exact source | Supported statement and boundary |
|---|---|---|
| H&E/pathology | JATS`Sec3/Par9`; `Sec25/Par44` | One section per tumor received pathologist-defined morphological region labels; H&E staining/imaging is described. Region annotation is not a spot-catalogue inclusion rule. |
| Physical spot detection/registration | JATS`Sec27/Par46` | Fluorescent probes/Cy3 images were used for alignment and spot detection after probe release. This is not a statement that the released tissue subset depends on H&E alone. |
| Tissue-associated selection metadata | Redacted README line28 | `ST-spotfiles/` is described as selected spots under tissue, used to subset raw gene-count matrices. This supports the intended role of those files. It does not provide the selection-generating code, a complete provenance history, or a test that RNA never influenced their construction. |
| Sequence-to-molecule counting | JATS`Sec29/Par48` | Read QC/mapping, HTSeq gene counting, spatial-barcode demultiplexing and UMI duplicate filtering precede use of UMI-filtered counts in analysis. Which exact exporter produced the pinned TSV row catalogue is not specified here. |
| Paper expression-analysis QC | JATS`Sec30/Par49` | A–D section matrices are merged six at a time and E–H three at a time; biotype restrictions, RPL/RPS/MT-/MTRNR removal and genes expressed in fewer than10spots are described; spots with fewer than300unique genes are also removed from the merged datasets. These are analysis-preprocessing statements. |
| Downstream normalization | JATS`Sec31/Par50` | Seurat3.1.4 `SCTransform`, residual-variance feature cutoff1.1 and section adjustment belong to subsequent analysis. These do not establish the contents of each released section matrix. |
| Released resource | JATS`notes3/p[1]` | Zenodo4751624 is described as processed count matrices derived from raw ST data and associated H&E images. No exporter/hash/stage crosswalk connects that wording to Sec30 or every current GitHub TSV. |
| Consumer analysis code | Rmd48,65,79–84 | The Rmd first discovers existing `data/ST-cnts/` files, attaches existing `ST-spotfiles`, then calls `InputFromTable` after importing `STutility`. It is a downstream consumer, not evidence that its input files already contain its own QC output. |

Paper Sec30 gives a narrative order of merging, gene filtering and spot filtering.
It does not fully specify whether the300-gene statistic is evaluated before or
after every preceding gene exclusion, or give per-row removal logs. Do not infer
that detail merely from sentence or function-argument order.

## What the pinned Rmd adds—and does not add

The Rmd imports `STutility` at line24, locates count matrices at48 and supplies
spot-selection paths at65. Its per-patient input call at80–83 sets
`min.gene.spots=20`, `min.spot.feature.count=300`, `platform="1k"`; the nearby
comment at74 describes gene detection across spots and minimum spot features.
A separate all-sample visualization object at138–141 uses50 and300. The exact
ordering inside the external `InputFromTable` implementation is not provided
or version-pinned in this file. Seurat/QC objects are constructed **after** the
count/selection paths are supplied.

These20/50settings differ from the paper's fewer-than10spot gene filter. They
must not be silently unified into one literal export recipe. Later Rmd steps
normalize with `SCTransform`(211–217), select variable/spatially correlated genes
and remove21ring-pattern genes for NMF(257–284), and manually retain NMF factors
for downstream clustering. These are analysis-specific gene/factor operations,
not proof that those genes or rows were removed from the distributed input TSVs.

A full-file static search found no `write.table`, `write.csv`, `write_tsv`,
`saveRDS`, `save(` or export call in this Rmd. No code in this inspected file
recreates `data/ST-cnts/*.tsv.gz` or `ST-spotfiles/*_selection.tsv`. This bounded
negative finding is not a claim that no exporter exists anywhere. Execution logs,
input/output hashes and pre/post-filter ID lists linking a producer to the actual
released file have not been established.

## The2/1/3missing IDs cannot identify their cause

The root worker owns the current ID-only comparison reporting A1/C1/D1 with
2/1/3selection IDs absent from the count catalogue. No expression values were
consulted to explain those differences here. Let S be the supplied selection-ID
set and C the count-file row-ID set. Observing S minus C establishes availability
differences. It does **not** identify a function C=QC(S,Y), an earlier capture/
counting/export stage, or a failed registration. The published thresholds alone
cannot identify which operation removed a particular ID.

In particular, do not relabel those IDs as zero-molecule spots, failed300-gene
spots, background, or successful QC removals. Establishing such a cause would
require the relevant producer/version, its pre-filter catalogue, the exact
operation and a row-level provenance crosswalk. Those links are absent from the
inspected evidence. A missing row is unavailable observation, not a measured zero.

The separate geometry/feature-producer delegate audits which metadata rows the
local encoder consumes. An encoder that uses all rows from S can establish its
own output order, but cannot establish the upstream origin of S or convert C
into an H&E-generated population. This note does not overwrite that delegate's
producer/geometry findings or the root's ID sets.

## Fair claim and immediate contract consequence

Use: **"The model predicts from H&E conditional on the supplied, versioned native
spot catalogue; upstream tissue-selection and count-export retention histories
are not fully reconstructed."** Do not claim image-only spot selection,
all-tissue coverage, or an unconditional whole-slide population from this audit.

Keep S, C, feature-output IDs and observation masks separately versioned. If the
prospective query uses retained supports, state that population and its fixed
denominator explicitly. If it instead targets all geometry-defined supports,
preserve unavailable positions and the resulting availability limitation; do not
zero-fill, silently remove endpoints or recompute the denominator. Those are
different estimands, not ordinary metadata cleanup. Proof of H-only catalogue
construction would require an auditable selection producer and inputs, not the
mere presence of a coordinate TSV or a paper QC paragraph.
