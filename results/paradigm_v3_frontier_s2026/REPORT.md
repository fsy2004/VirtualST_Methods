# Wave 2 Frontier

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
