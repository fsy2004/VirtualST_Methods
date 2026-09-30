# HER2ST fixed native geometry and boundary reports

2026-09-30, PLAN4.41 / D103. Requested/accepted gpt-6.1-sol / ultra. **Eight original H&E JPEGs were fully decoded and their actual labelled overlays were inspected. The fixed nearest-cardinal support supplies seven nonempty tumour/connective reports; H1 has no such boundary and remains an explicitly unavailable report.** This closes the small geometry dependency for candidate A without reading numeric RNA, fitting, computing molecular outcomes, changing raw inputs, editing core/Git, or releasing science. Recovery is bound by `manifests/context_recovery_m1_geometry_v001.json`.

## Registration and source identity

The sole source remains author repository `almaan/her2st` at `85df7411b987a7dec3feff9718b869a7a82091ec`. The prior access/input manifests supply the unchanged local H&E, selection, label and ID paths. B1 uses its original `data/HER2ST/{pin}/B1/` layout and the separately cached original pathologist labels. Seven new sections use the existing ignored acquisition directories. Source SHA-256/bytes and output hashes are in `manifests/m1_her2st_geometry_v001.json`; no raw source is added to Git.

Selection row order defines the native field. Each selection's exact integer `(x,y)` gives `xxy` spot identity, and finite label coordinates rounded half-even join uniquely to it. The selection's **actual `pixel_x,pixel_y`** determine original JPEG crop centers. The selection's adjusted `new_x,new_y` map affinely to those pixels with maximum Euclidean error **0.007009 pixels** across all eight sections. The original annotation-pixel coordinates map with the same precision using separate horizontal/vertical scales and a vertical flip. Directly overlaying annotation pixels on a native JPEG would be wrong.

Canonical integer-grid affine fits have maximum residuals **38.65–67.73 pixels** because the actual adjusted center locations differ. Integer IDs supply native array topology; fitted regular-lattice pixel centers must not replace the source coordinates. All 3,487 original selected centers and one-median-pitch crop boxes lie inside their respective JPEGs. No geometry site was removed for RNA availability.

All eight `work/m1_geometry/{section}_native_label_overlay.png` files were opened with `view_image`, not inferred from dimensions or a completed render command. A1/C1 show invasive-rich tissue adjoining the left connective bands; B1 aligns invasive tissue on the left, central connective tissue and right adipose; D1/F1 show dispersed cardinal interfaces; E1 has a small connective patch at the upper left and extensive other classes; G2 has central adipose with irregular invasive/connective interfaces. H1's lower-left invasive labels are largely separated from upper connective labels by in situ/other classes, consistent with zero direct cardinal pairs. These checks establish coordinate/tissue compatibility, not an independent reclassification of the pathologist labels or exact capture footprints.

Only the indispensable G1-named annotation PNG was additionally acquired: **21,774,711 bytes**, pinned Git blob `1ea21b58501dba6e3be501c4cc7845f319c22f6e`, SHA-256 `28d4c8f404aa40c226734a21c466433958ac6a34e2d031938ce0d4e8354cbda3`. Its purpose/bytes/version/rights were recorded before download in ignored `work/m1_geometry/G1_annotation_acquisition.json`; HTTP200, byte count and Git blob verified. Its 5806×6140 raster visibly contains the same G2 anatomy as the 9326×9863 JPEG after dimension scaling. The raw annotated thumbnail and `G1_named_annotation_with_G2_labels.png` were both inspected: the adipose center, curved upper in situ region and lower/right invasive boundaries match the G2 labels. A fixed tissue-pixel diagnostic gives grayscale correlation 0.940728 and RGB mean absolute difference 7.0200/255 under dimension scaling; vertical/horizontal/both flips give correlations −0.02844/0.07088/−0.07706. This image-only diagnostic supports the visual pairing and is not a biological validation metric.

The label keys match G2 selection **467/467**; G1 selection matches only 393, with 74 label-only and 48 G1-only keys. Preserve `G1_annotated.png` as its literal source name and **keep G2 as G2**. The visual evidence resolves practical pairing to G2; it does not explain why the author used the discrepant annotation filename. No other annotation PNG, unlabelled section, RNA-derived enrichment or learned segmentation was fetched. The supplied pathologist H&E **spot annotations** are declared external deployment inputs for all arms; no polygons or mask model were inferred from their raster outlines.

## Fixed graph, support and query bank

The native adjacency is exactly one cardinal step: `|dx|+|dy|=1` on original integer grid IDs. There are no diagonal, kNN, radius-expanded or gap-bridging links. The graph is constructed once before queries and has:

- Cross-boundary edges oriented `[plus_stroma, minus_tumor]`, with stroma=`connective tissue` and tumor=`invasive cancer`.
- Same-class cardinal edges for the six known author classes: invasive cancer, connective tissue, cancer in situ, breast glands, adipose tissue and immune infiltrate. `undetermined` supplies no anatomical linkage. These edges use lower selection index as plus and higher as minus.
- All selected nodes, including isolated nodes, unknown labels and unavailable count rows. An isolated/unsupported node retains its baseline prediction in candidate A.

All edges are one nominal native pitch; geometry weights are equal, `omega_e=n/(2m)`, giving mean weighted degree one over **all** retained nodes. This normalization is independent of outcomes and keeps graph size from silently changing the relative ridge scale. The full cohort graph has **5,074 edges = 189 boundary + 4,885 within-class**, with 356 isolated nodes retained.

| Section | All sites | Count IDs | Boundary / within edges | Unique stroma / tumor boundary sites | Boundary component edge counts | Median cardinal pixels |
|---|---:|---:|---:|---:|---|---:|
| A1 | 348 | 346 | 19 / 584 | 14 / 17 | 10,9 | 218.215588 |
| B1 | 295 | 295 | 12 / 356 | 8 / 10 | 9,3 | 289.289612 |
| C1 | 177 | 176 | 11 / 279 | 9 / 9 | 8,1,2 | 290.667019 |
| D1 | 309 | 306 | 33 / 412 | 27 / 27 | 1,3,1,6,2,13,4,1,2 | 291.417721 |
| E1 | 587 | 587 | 5 / 831 | 4 / 4 | 1,4 | 290.959329 |
| F1 | 691 | 691 | 66 / 1108 | 40 / 55 | 9,30,1,5,5,2,4,2,7,1 | 290.851047 |
| G2 | 467 | 467 | 43 / 499 | 35 / 38 | 1,17,2,4,1,2,12,4 | 290.375587 |
| H1 | 613 | 613 | 0 / 816 | 0 / 0 | None | 291.260563 |

The primary report is uniform over **all** fixed boundary edges for each source group. Boundary components are connected components of the graph induced on boundary endpoints, including their within-class cardinal links; they are ordered by minimum boundary-edge index. Each component has a uniform secondary report. Single boundary-edge reports are shared fitting augmentation rights, not extra patients. The frozen bank contains **8 primary placeholders, 36 component and 189 edge queries = 233 total**, with one unavailable H1 primary. No favorable component or minimum support cut was selected after outcomes. E1's sparse five-edge support and one-edge secondary components remain explicit; nonempty geometry does not certify adequate statistical or biological support.

For each available report, nonnegative edge coefficients sum to one; `A_q=gamma_q'B` has total coefficient zero, positive stromal mass one and negative tumour mass minus one. Endpoint multiplicity induces the native region marginals. This is a **paired induced-region contrast**, not whole-tumour versus whole-stroma means. All arms receive the same support, descriptors, component and edge augmentation. Do not inflate inference units by site/edge/query counts.

The original primary Methods supply **200 µm nominal centre-to-centre array pitch**. Per-edge output includes exact pixel distance, adjusted-grid distance, one native grid step and 200 µm **nominal** pitch. The 164.51–366.33 pixel range across sections illustrates why actual center coordinates and the per-section median are retained. Scanner microns-per-pixel, local tissue micron distances, capture diameter and capture area remain `None`. This is point-indexed native measurement support, with no inferred stromal micron band, capture footprint or assay saving.

## Pre-outcome missingness

Retain A1 `17x14,18x20`, C1 `18x20`, and D1 `11x17,17x14,18x20` as normal geometry nodes with `count_row_present=False`. Never zero-fill, delete a node, alter `B`, or renormalize a fixed report when its measured row is unavailable. A query with any nonzero coefficient on such a node has `truth_available=False` and the exact missing IDs. **None of these six sites has a nonzero coefficient in any frozen boundary report**, so all seven nonempty primary reports and all boundary components have complete ID-level count-row support. This statement concerns IDs only, not valid numeric expression or panel coverage.

F1 source row 120 and G2 rows 264,279,281,283,285,301,311,324 contain literal `NA` coordinates. Their complete source rows, source row numbers and labels are retained in `unmatched_label_rows` and the manifest. They are neither moved into the graph nor reconstructed from `Row.names`. No finite selected site lacks a joined label; no count-only ID is silently discarded. A1's absent CD3E remains outside this geometry module and is handled by the root's prospective assay-panel contract.

## API and verification

`src/m1_her2st_geometry.py` exposes `source_paths(repo_root, section)` and `load_geometry(repo_root, section)`. The root confirmed selection ordering and the path helper before depending on them. The path keys are `he_image,selection,labels,count_ids_metadata,count_file`; B1's ID-only fallback reads binary gzip first fields and performs no numeric RNA conversion.

`load_geometry` returns `spot_ids[n]`, `grid_xy[n,2]`, `grid_adjusted_xy[n,2]`, `pixel_xy[n,2]`, exact `compartments[n]`, `count_row_present[n]`, `edges[m,2]`, incidence `B[m,n]`, `omega[m]`, edge-distance metadata, `query_gamma[q,m]`, `query_rows[q,n]`, availability flags and definitions. The primary is `query_definitions[0] / query_rows[0]`. H1's zero placeholder is **unavailable**, not a measured zero molecular contrast. Full selection-ordered geometry and sparse gamma/operator rows are saved under ignored `work/m1_geometry/{section}_geometry.json`; each query and section has a fingerprint in the small committed manifest.

Eight targeted tests passed with `python -m unittest discover -s tests -p test_m1_her2st_geometry.py -v` (final 0.424 seconds). Tests cover cardinal/orientation and component construction, induced masses and weight normalization, graph/query invariance to missing RNA rows, retained literal NA rows, unavailable H1-like reports, duplicate/unmatched IDs, the B1 layout and binary ID-only reader, and all eight live geometry counts/mapping bounds. The initial `float('NA')` interface defect was corrected before the final audit; an initial unittest module invocation failed because `tests` is not a package and the discover route was used. Neither failure touched scientific outcomes. These tests establish computational contracts only.

Additional annotation download took **3.30444 seconds**; full eight-JPEG decoding and overlay rendering took **18.69817 seconds**. Geometry plus source-hash audit took **0.109375 CPU / 0.395117 wall seconds**. Peak rendering memory was not measured; the attempted Windows memory query returned unavailable and is recorded as such. No scientific fit, RNA outcome, server or remote mutation occurred. The report/manifest retain source/group/use-history limits: these eight author groups do not become fresh independent confirmation patients through this preparation.
