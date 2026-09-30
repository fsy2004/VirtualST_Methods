# No2A paired-image and geometry-only report audit

2026-10-01 Asia/Shanghai. Requested/accepted gpt-6.1-sol / ultra; no fallback, separate runtime identity unavailable. Independent RNA-blind audit under PLAN4.46/D109. Sole repository `C:/Users/fsy/Desktop/VirtualST_Methods`; root owns core/Git, patient roles and prospective scientific cards. This stream reads source geometry/images and acquisition metadata only. No HDF5 file, numeric RNA matrix, `data/indices/indptr`, author expression analysis, marker outcome or learner fit was opened.

**Decision: paired No2A image/coordinate convention passes a bounded technical visual audit, and a geometry-only two-report bank is ready for a prospective measurement card.** All2575 source `in_tissue=1` native sites are retained. This does not establish physical scale, quantified registration accuracy, biological compartments, measurement headroom or efficacy. The distinct XeniumNo2 TIFF is not used in this No2A Visium audit.

## Actual sources and checks

The complete acquisition contract `literature/innovation_20261001/ncche_acquisition_contract_v001.json` and report were read. The contract binds the original author [No2A Visium archive](https://kero.hgc.jp/cgi-bin/download/Ad-SpatialAnalysis_2024/Visium/Visium_FFPE_LUAD_No_2A.tar.gz), the article/resource identity, one author LUADNo.2 patient and FFPE sectionA. This audit rehashed the extracted spatial objects below against that contract. It did not reopen the archive or reverify the acquired molecular headers. Patient/assay/probe facts retain the acquisition agent's evidence and limitations.

| Spatial input in `work/research_20261001/ncche_acquisition/` | Bytes | SHA-256 |
|---|---:|---|
| `visium_no2a_tissue_positions_list.csv` |186209|2c0c4d9c9de105c9d778392f4caff93e6b683ece2b40686de19a7d537d11cd2e|
| `visium_no2a_scalefactors_json.json` |164|352571fea30410e17fd52928d6f8cd18e361f0e4e68542183812a74c59282d2f|
| `visium_no2a_tissue_hires_image.png` |5442744|95bc419253c9568a788a1deffa568d06e4797b4dedc2f242d72af72d942f7d36|
| `visium_no2a_aligned_fiducials.jpg` |1622602|76d70711e13aa8124acb91913087e63ee708a5fee45bc568ca31361a93407bf3|
| `visium_no2a_detected_tissue_image.jpg` |1791490|c4bba83267f8a4c98dafa784d5c13725e79f2859af39080e5d1131506914b468|

The CSV is headerless, with4992 unique barcode rows and six columns interpreted as `barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres`. The corresponding [official10x spatial-output documentation, version3.1](https://www.10xgenomics.com/support/software/space-ranger/3.1/analysis/outputs/spatial-outputs) was consulted on2026-10-01. Its coordinate/scalefactor definitions support the mapping; this documentation version does not identify the original sample's processing software version. Display x is full-resolution column and y is full-resolution row, with image origin at the upper left. Multiply both by the actual `tissue_hires_scalef=0.13126805`; no rotation, reflection or fitted registration is introduced.

The hires PNG and both QC JPEGs are2000x1762. All4992 scaled spot centers, including2575 in-tissue and2417 source out-of-tissue centers, fall within `[0,2000) x [0,1762)`. The retained native centers span full-resolution x1419–9883 and y4055–12203, or hires x186.26936295–1297.32213815 and y532.29194275–1601.86401415. The source spot-diameter tag maps to11.20540673 hires pixels for visualization only; it is not an independently calibrated physical diameter or mpp.

## Visual inspection and its limits

The original hires H&E, aligned-fiducial JPEG, detected-tissue JPEG, newly generated in-tissue overlay and all-spots overlay were actually displayed and inspected. The supplied fiducial rings broadly center on the visible printed frame. The retained points cover the stained foreground within that frame, including the central/lower tissue body; the source detected-tissue image shows the same broad support. Some tissue extends above/right of the capture frame and therefore has no native measured spots in this bank. Local cavities, small gaps and tissue edges remain present. This is a whole-image qualitative correspondence check, not a pixel-level foreground classification or a numerical landmark-error estimate.

No semantic region was inferred. Green/yellow overlay colors encode only the predefined x split, not connective tissue, invasion, cell type or immune state. Source `in_tissue` flags were reused without resegmentation or favorable exclusions; their complete algorithm/manual-processing lineage is not independently reconstructed here. Scaled dots display centers, with an arbitrary plot size rather than assay-support circles. Original pixels are unchanged. PNG DPI, source spot estimates and serial-section proximity do not establish scanner mpp, capture area, deformation error or biological registration accuracy.

## Frozen geometry-only operator construction

Sort the2575 retained barcodes lexicographically; preserve their original CSV row indices. Molecular values must later be explicitly joined by barcode; the NPZ order is not asserted to equal HDF5 column order. Give every retained native site equal spatial mass1/2575, independent of library depth or any RNA value. Let x_j be its full-resolution image column. Uniform positive image scaling gives the same bank mathematically.

For the first report, set t=median(x)=7356, corresponding to hires965.6077758. Right means `x>=t`, including all3 median ties:1289 sites. Left means `x<t`:1286 sites. Define

\[
a_{1j}=\mathbf1(x_j\ge t)/1289-\mathbf1(x_j<t)/1286.
\]

For any frozen native expression/fraction field Z, `a1 Z` is the right-minus-left equal-site mean contrast. Its coefficients sum to zero and absolute sum is2. It is a generic image-axis localization contrast.

For the second report, use the mean x_bar=7343.803883495146 and

\[
a_{2j}=(x_j-\bar x)\,/\sum_k|x_k-\bar x|,
\quad \sum_k|x_k-\bar x|=3189905.4330097088.
\]

Its coefficients sum to numerical zero, with absolute sum1. `a2 Z` is a centered image-x association/gradient score in Z units. It is not a derivative per micrometre or a physical slope. Both rows annihilate a constant field; the2x2575 bank has rank2. The common native support, direction and x-threshold were fixed before any marker outcome. This bank does not define a heterogeneity endpoint or a biological tolerance.

The ignored NPZ is `work/research_20261001/no2a_geometry_audit/no2a_geometry_reports_v001.npz`,397165B,SHA6011bccfc023d2e47fe70d8d7c66fa9d2332a6485b1cba2b988d961d454442f8. It contains barcode IDs, CSV rows, native array rows/columns, full-resolution and hires xy, equal-site mass, operator rows, report names, right-group membership, median and scale. The script and geometric arithmetic checks are saved in the same ignored directory. No coordinate or weight is inferred from C,L, molecular clusters or model predictions.

## Prospective measurement boundary

Root must freeze the actual marker/program definition, probe-catalogue denominator, scaling and aggregation order before reading counts. The original externally justified CD3D/TRAC pair remains unchanged; its No2A inclusion is source-header evidence, not measured signal. This report computes no library depth, zero fraction, report value, sampling variance, corrected energy or attainable gate. A geometric bank that passes visual checks may still have no useful molecular signal.

Conditional Binomial fractions, independent site errors and their sampling-variance formulas are observation assumptions requiring the prospective assay contract. Cross-site covariance/overdispersion and FFPE probe capture can change uncertainty; this audit supplies no unbiased risk or coverage theorem. A nonlinear heterogeneity statistic computed from noisy C/L is not automatically the heterogeneity of the predictable mean field. No nonlinear bank, corrected nonlinear truth, empirical covariance calibration or distribution-tail endpoint is created here.

No2A is one section of one source patient. Two reports and2575 spots do not create independent patients or an untouched comparison, calibration cohort or biological-validation result. Source/rehosting and foundation-pretraining overlap remain as recorded upstream. Existing M1A/count-measurement/operator/C17 failures, ncal0/qInfinity, closed budgets and reserved final-mainline/material-scope decisions are unchanged.

## Deliverables and rights

Owned durable outputs are this report and `ncche_no2a_geometry_audit_v001.json`; overlays, NPZ, script and numerical geometry receipt remain ignored/local. The audit invocation completed without RNA reads or fitting; source hashes, visual-read depth and array checks are explicit in JSON. The article'sCC-BY4.0 notice and original public processed-file access are upstream acquisition evidence; no file-specific redistribution license was independently established. Keep binary source images/positions and derived support bundles local/ignored. No external code was copied. Root alone integrates these artifacts and freezes any later measurement/scientific card.
