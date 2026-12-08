# Paradigm v3.0 MOSAIC

Evidence mode **measured**
Device **cuda**
Elapsed **2007.72 seconds**

## Assumptions & Choices

| Choice | Setting |
| --- | --- |
| Seed and optimization | 2026 by default. P1 uses 12 AdamW epochs with weight decay .01 and cosine decay from .003 to .0003. E3 uses 120 cosine-scheduled updates per objective with up to 256 source groups or informative tables per update. Smoke uses reduced models and steps with artificial expression. |
| P1 source validation | Reserve the outer 20% of occupied source blocks ordered along the longer axis, with lattice coordinates breaking ties. The HD partition is shared between both regimes. Fit the panel, parent ridge, and heads on training counts. Select each candidate temperature by pooled source-validation multinomial NLL, breaking ties by grid order. Optical halo context can cross the split. |
| Native support | Fixed assay-frame cache geometry. Legacy cache occupancy is assay-selected. CRC and P2 share one donor. TMA donor IDs are unresolved. |
| P1 family and supervision | HD Regime A fits 256-to-64 um source blocks and transfers to 64-to-16 um. Regime B fits source 64-to-16 um. Xenium scores 4x4 subtiles per 55 um tile using registered cell centroids. Parent totals come from one optical ridge per family. The breast technical replicate is reported descriptively outside donor-held-out analysis. |
| P1 panel and scale | Source-only log-count variance ranks the atlas-variable candidate set and retains eligible prespecified markers. Scores use raw UMI multinomial NLL and conditional fractions. Fixed 4x4 parent blocks support paired comparisons. |
| E3 gene roles | Salted stable-ID ordering assigns up to 500 held genes before any source count access. Up to 100 measured source anchors. Query sizes are prefixes of the frozen held order. Independent atlas pseudobulk profiles supply descriptors. Only source anchor counts supervise odds. Exact source and score odds use count tables capped by deterministic table subsampling, with a per-table upper margin of 128 to bound exact enumeration. |
| Spot level and scale | Five frozen STNet folds and external refit. Frozen 250/50 panel, native log1p(CP10k), full-width DualFM ridge with matched archived penalties when available, and FP64 zero-mean band projections. For missing-library rows the protection audit uses all optical rows; positive-library metrics also report the measured-support bias difference. |
| Compute layout | Measured P1 windows group 4x4 fine HD, 2x2 coarse HD or 8x8 Xenium parents with four windows per step on CUDA devices with at least 48 GiB. FP16 optical slides can also reside on those GPUs when their payload fits within 40% of free VRAM. GPU convolutions and readouts use BF16 autocast when supported. cuDNN benchmarks up to two algorithms per shape. |
| Cell geometry and controls | Prefer registered H&E exports with optional assay ID linkage. Raw Xenium segmentation is an assay-derived geometry fallback. Missing nuclei use cell polygons scaled by .55 about polygon centroids, retaining valid nested masks. Uses exponential contacts, local degree-preserving swaps and area/density strata. |
| Run seed | 2028 |
| Cell ROI limit | 8000 |
| Active slide RAM preload | True |

## Stage results

### v3_highres_p1

Scored rows **37236**.
[Stage CSV](tables/table_v3_p1_highres.csv)

Prediction used a separate optical worker. RNA files opened **0**.

- visium_hd_crc boundary status is `no_manual_geojson_skipped`.
- oliveira_p2 boundary status is `no_manual_geojson_skipped`.
- visium_hd_11mm_tma boundary status is `no_manual_geojson_skipped`.
- xenium_breast_rep2 boundary status is `no_manual_geojson_skipped`.
- xenium_lung boundary status is `no_manual_geojson_skipped`.

Pathology boundary profile rows **0**.
Technical replicate diagnostics **xenium_breast_rep2**.
