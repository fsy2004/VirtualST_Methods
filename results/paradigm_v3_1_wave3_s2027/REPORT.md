# Wave 3 Paradigm v3.1

Evidence mode **measured**.

## Benchmarks

| Stage | Rows |
| --- | ---: |
| v31_native8um | 36 |
| external_sota_highres | 64 |

## Assumptions & Choices

| Choice | Protocol |
| --- | --- |
| Regime A | Pool native HD8 source rows directly into 64 um labels. Learn the allocation of 16 such labels inside 256 um optical windows. The model is evaluated on smaller physical apertures inside a 64 um target root. |
| Regime B | Pool source HD8 rows directly into 16 um labels inside 64 um roots. Evaluate native HD8 without any source HD8 count supervision in either regime. |
| Optical apertures | Pool all 8x8 Midnight and 7x7 Phikon post-convolution tokens in each HD quadrant before physical context. Integrate the 4x4 dense PixNet positive intensities to 2x2 after its readout. Xenium uses 4x4 subtiles. |
| Source split and fit | Use the Wave 1 outer 20% spatial block split within each sole source donor. AdamW uses 12 epochs, .003 to .0003 cosine LR, .01 decay. Fit raw count multinomial losses with a separate pooled-anchor morphology budget term. Select full-model tau on source spatial validation. Model RNG seeds are derived from the run seed and model identity. |
| Gene panel | Stage 1 uses up to 32 inner-training anchor IDs ranked by independent atlas variation. No source-count panel selection. ROI fits reuse the same recipe with the four prespecified markers, in separate models after E3. |
| Root mass | Ridge penalty .1 on source log1p counts using optical token mean/SD. E3 transfers the root coefficient vectors to held genes by descriptor ridge. All arms multiply their shares by the same H&E-only mass. |
| E3 masking | Hash order over the source feature header intersected with an independent atlas, before opening any count values. HD reserves 400 IDs, scores the 50/150/300 held prefixes and audits 100/250/500 total-gene queries. Xenium reserves remaining eligible IDs after at most 100 anchors and scores all measured held IDs. Exclude 20% of anchors from the optical and inner router fits. |
| E3 routing | Use the top 16 source fit-only centered optical directions. Fit exact fixed-margin odds with .05 AdamW decay and .01 mean squared contrast. Keep the optical backbone and shared budget frozen. Tau is contrast shrinkage in log b + tau*c. Minimize pseudo-unseen Conditional_NLL with Within_PCC maximized on ties. Refit the router on seen spatial training rows with all anchors after freezing tau. |
| E3 controls | Match descriptors across arms. Shuffle within independent atlas abundance and variance strata. Ridge uses the same frozen h_a. Alpha v2.4 uses Wave 1's alpha head with native token mean/SD inputs. |
| Scoring | Use UMI counts and within-parent fractions. Octave bands use log1p predicted and observed aperture mass on the exact adjacent 8 um graph. Score fixed-margin tables on a seeded common set of adjacent siblings and distinct genes. Wilcoxon compares Full against each control across occupied 4x4 blocks of 64 um roots. Report the CRC/P2 alias and breast technical replicate under their recorded donor IDs. |
| ROI selection | Use fixed physical windows, ranked by mean marker log1p(count) variance on observed native support with at least 50% coverage. Use one ROI per width and slide. Signed gradients are right/down per um on the upper quartile of absolute ground-truth gradients by marker. |
| Runtime | Wave 1 slide-local FP16 RAM preload, VRAM residency when it fits, eight windows per batch on a large GPU, BF16 autocast for optical convolutions, FP64 projection and scoring. Smoke uses compact synthetic cohorts and reduced fit steps. |
| External head scope | The published model mechanisms are adapted to the matched DualFM caches. Each head is trained on this benchmark's source assay and frozen split. |
| Spot inputs | Wave 1 STNet donor folds, frozen panel and native log1p CP10k. The neural heads use 16 fixed Gaussian projections per FM channel vector, preserving each FOV, flip and token pool. Use 8 nearest spots, mean optical slide context, and centered dimensionless coordinates. Train 12 epochs with equal donor weight, AdamW .003 and .01 decay. |
| Cell inputs | Use registered H&E masks and the Wave 1 panel and source-donor split. Cap H&E selection at 12,000 cells before assay linkage. Use 12 nearest cells within 70 um, log1p raw counts, AdamW at .003 for 12 epochs, and .1 GHIST morphology loss weight. |
| Statistical units | Average spot sections within donor and cohort, then pair donor means for two-sided Wilcoxon tests. Cell summaries describe the independent lung target. |
| Scale-decoupled halo | Add a tile-constant cross-tile shift after the local nonlinear optical path. Subcell damping is zero. Select tau on the Wave 2 source spatial validation grid. |
| Hybrid calibration | Ridge penalties are .1. Fit ridge and the residual on inner training anchors, select the two scales on pseudo-unseen source anchors by conditional NLL, then refit on all seen source anchors. The Wave 2 affine backbone is shared by all E3 arms. |
| External high-resolution supervision | Use the same native dual-FM inputs and measured source apertures. Use parent-sum Poisson for iStar, log1p MSE plus cosine for TRIPLEX, log1p MSE for DeepSpot and source aperture retrieval for BLEEP. Allocation metrics use common optical parent mass. Score raw iStar mass separately. |
| External high-resolution target | Use 16 um HD and 13.75 um Xenium. Score log1p mass on the registered 0-32 um band. Pair macro-block metrics within each slide and preserve donor identities. |
| Prediction boundary | The optical worker uses a file allowlist, source fit state, and HDF5 denial. The controller opens query RNA after prediction. |
| Run seed | 2027 |
| Active slide RAM preload | True |

## References

- [iStar](https://www.nature.com/articles/s41587-023-02019-9)
- [TRIPLEX](https://arxiv.org/abs/2403.07592)
- [DeepSpot and DeepSpot2Cell](https://github.com/ratschlab/DeepSpot)
- [BLEEP](https://proceedings.neurips.cc/paper_files/paper/2023/hash/df656d6ed77b565e8dcdfbf568aead0a-Abstract.html)
- [HisToGene](https://doi.org/10.1101/2021.11.28.470212)
- [GHIST](https://www.nature.com/articles/s41592-025-02795-z)
