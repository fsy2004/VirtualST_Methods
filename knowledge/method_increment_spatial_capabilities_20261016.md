# Spatial methods: increment as speed, coverage and a new operation

2026-10-16. Selected original Results/Methods and author manuscript reads, not a
systematic survey or reproduction. Source ledger:
literature/method_increment_20261016/spatial_capability_sources.jsonl.

| Method | Verified increment/capability | Information and evidence boundary | Construction lesson for VirtualST |
|---|---|---|---|
| iSTAR, Nature Biotechnology2024 | Author-reported9min versus XFuse1969min, ratio218.78;8um superpixel reconstruction | RTX2080Ti; reused pretrained HViT. Xenium breast benchmark:313genes/two adjacent sections from one patient; gene images normalized[0,1]. No exact aggregate accuracy percentage extracted from plotted RMSE/SSIM. | Recast the computation and align weak supervision with the measurement support; charge inherited representation costs. |
| iSCALE, Nature Methods2025 | MS application predicts3145genes at2013871superpixels over418mm2, using11daughter captures/36912observations. Normal cross-patient example: about half the genes have Spearman>.45 at64um. | Multiple spatial captures inform the target scene; the five-capture gastric comparison gives more information than each single-capture iSTAR model.99/100 significant genes is not99%accuracy. | Extend the scientific scene and the information design; a large output grid alone does not establish fine correctness. |
| Tangram, Nature Methods2021 |1237mapping genes with29816withheld genes; half the withheld genes exceed spatial correlation.62 in the reported Visium example. | Reference RNA contains the queried genes, and target spatial RNA anchors mapping. This is reference-guided inference, not H-only deployment. | A sparse observed panel can locate a complete molecular reference; replacing target-RNA mapping with a learned H-only bridge is a separate method. |

The iSTAR numerical runtime is in the author manuscript p5 and Computational
efficiency(pp10-11); its Methods define weak spot-sum supervision and reused
pretrained image features. iSCALE Results/Figs3-5 distinguish in-sample spatial
reconstruction from out-of-sample prediction. Tangram Fig4/Methods distinguish
withheld mapping genes from genes absent in its molecular reference.

Our inference: a useful template first changes the inferable object or the
information requirement, then demonstrates a practical gain with a decisive
comparison. A universal percentage threshold cannot be read from these papers.
Our adaptive raw-count-deviance reductions, normalized-image errors, correlation
increments and molecular coverage factors describe different quantities.

For the present project, the strongest new target to investigate is a calibrated
H-only bridge to a reusable molecular reference with substantially less paired
supervision and queries outside the paired panel. The new operation, its
identifiability assumptions, strongest same-information comparator and minimal
test must be specified before fitting. This does not select a final mainline or
establish a capability, and it does not authorize a large dataset download.
