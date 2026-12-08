# AllocST: Conservative Coarse-to-Fine Virtual Spatial Transcriptomics from Histology

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official code and verified benchmark artifacts for **AllocST** (*AllocST separates expression abundance from spatial allocation in histology*), by Shenyi Fang, Chenrui Xu, and Caoyi Si.

![AllocST overview](results/publication_figures/fig1_architecture_and_identifiability.png)

## Overview

A coarse spatial transcriptomic (ST) capture region constrains total expression abundance while leaving sub-spot localization unresolved. **AllocST** reformulates histology-to-ST super-resolution as conditional spatial allocation under exact double-precision (`FP64`) finite-volume conservation of an H&E-predicted parent total, with zero target RNA accessed during prediction.

Key components implemented in this repository:

- **Dual foundation-model optical token pyramid** combining frozen `Midnight` (`16 x 16`) and `Phikon-v2` (`14 x 14`) spatial token grids with physical aperture integration (`src/virtualst/models/`).
- **Scale-decoupled multiscale halo (`coarse_bias`)** resolving coarse-supervision scale coupling where affine cross-tile context collapses immediate `16 -> 8 um` within-parent contrast on native `8 um` Visium HD measurements (`src/virtualst/models/conservative_spatial_field.py`).
- **FP64 finite-volume projection** preserving image-predicted parent totals to machine precision (`max relative error <= 6.2e-16` across native evaluations).
- **Bitwise-invariant open-vocabulary gene router** conditioning per-gene allocation on frozen independent reference atlas descriptors (`src/virtualst/models/conditional_gene_router.py`), verified for exact `torch.equal` insertion and permutation invariance (`|Delta| = 0.0`) on audited probes.
- **Protected spot-level regression and cell-mask niche readouts** alongside matched-backbone implementations of 2023–2026 external spatial transcriptomics heads (`PixNet`, `iStar`, `DeepSpot`, `TRIPLEX`, `BLEEP`, `HisToGene`, `GHIST`, `DeepSpot2Cell`) in `src/virtualst/baselines/sota_2026_adapters.py`.
- **Two-process zero-RNA prediction isolation** auditing file opens and blocking HDF5 access inside prediction workers (`rna_files_opened_in_predict = 0` across 31 audited workers).

## Summary of Verified Results

All manuscript figures and tables are generated directly from versioned CSV/JSON exports in `results/`.

| Evaluation | Setting | Key Verified Finding | Trade-off / Scope Boundary |
| --- | --- | --- | --- |
| **Native 8 um Visium HD** (527,744 bins, 3 seeds) | `64 -> 8 um` & `16 -> 8 um`, zero 8 um training labels | Scale-decoupled `AllocST` lowers Regime B `64 -> 8 um` NLL (`12.87 -> 12.56`), ranks #1 on `4/4` `64 -> 8 um` metrics, and improves `16 -> 8 um` NLL in `6/6` paired runs vs affine. | Simpler heads (`no halo`, `DirectSoftmax`) retain higher immediate `16 -> 8 um` PCC (`0/6`). |
| **Matched High-Res External Heads** (`ext_fixed`, 16 / 13.75 um) | Identical frozen Dual-FM caches & predicted parent totals | `AllocST` ranks #1 on `3/3` coarse-supervised HD (`Regime A`) entries for `Within_PCC` & `0-32 um` Octave, and `2/2` Xenium entries (lung `0.1964` PCC, `9.746` NLL). | `iStar` style leads fine-supervised `16 -> 16 um` HD (`Regime B`); `BLEEP` style leads `Graph_SSIM`. |
| **Open-Vocabulary Held Genes** (Xenium & HD) | Atlas-described genes held out from direct ST supervision | `120/120` Wave 3 rows pass bitwise insertion & permutation checks (`|Delta| = 0.0`); cross-organ lung (92 genes) improves `Within_PCC` (`0.1570` vs `0.1517`) & `Conditional_NLL` (`0.8934` vs `0.9000`) over descriptor ridge. | Sparse HD Regime B (119 source validation tables) degrades `Multinomial_NLL` (`15.54` vs `7.28`). |
| **Multi-Cohort Spot & Lung Cell Niche** | 83 slides / 39 donors (4 cohorts) & 11,306 lung cells | P08 full-optical bias drift `<= 1.22e-15`; STNet `Graph_SSIM` gain vs 46,080-D Ridge survives 180-test Holm (`p_adj = 4.29e-5`); Lung niche cuts `Log_MSE` (`0.2635` vs `0.3411 / 0.4037`). | Spot PCC delta vs Ridge is tiny (`+0.00028` on P08); degree-preserving `26.6%` local rewiring matches real cell graph. |

## Repository Structure

```text
VirtualST_Methods/
├── src/virtualst/
│   ├── models/
│   │   ├── conservative_spatial_field.py   # Dual-FM pyramid, scale-decoupled halo, FP64 finite-volume projection
│   │   └── conditional_gene_router.py      # Bitwise-invariant open-vocabulary hybrid gene router
│   ├── baselines/
│   │   └── sota_2026_adapters.py           # Matched-backbone 2023-2026 comparator heads
│   └── server/                             # Modular high-res, super-res, E3, spot, and cell runners
├── scripts/
│   ├── 33_server_paradigm_v3.py            # Multi-seed high-resolution, spot, and cell benchmark runner
│   ├── 34_server_paradigm_v3_frontier.py   # Native 8 um, open-vocabulary E3, and ROI export runner
│   ├── 35_server_paradigm_v3_1_wave3.py    # Scale-decoupled native 8 um, external SOTA, hybrid E3, and spot/cell runner
│   └── 36_render_publication_figures.py    # Deterministic publication figure generator (Figs. 1-5 + manifest.json)
├── tests/                                  # Unit, conservation, invariance, and synthetic end-to-end tests
├── results/
│   ├── publication_figures/                # Editable SVG + 300-DPI PNG plates (Figs. 1-5) and SHA256 manifest.json
│   └── paradigm_v3*/                       # Audited CSV result tables, summaries, and zero-RNA worker receipts
├── DATA_MANIFEST.json                      # Dataset inventory and provenance
└── requirements_server.txt                 # Python dependencies
```

## Quickstart & Verification

### 1. Environment Setup

Install PyTorch with CUDA (or CPU for unit tests), then install remaining dependencies:

```bash
pip install -r requirements_server.txt
```

### 2. Run Unit & Synthetic Pipeline Verification (No Raw Datasets Required)

```bash
# Run core model, conservation, invariance, and matched-adapter tests
pytest -q tests/test_paradigm_v3_1_adapters.py tests/test_copir_and_affine.py tests/test_copir_2dgs_field.py

# Run synthetic end-to-end 4-stage benchmark with two-process zero-RNA isolation audit
python scripts/35_server_paradigm_v3_1_wave3.py --stage all --smoke-synthetic --output-dir /tmp/allocst_smoke
```

### 3. Re-render Publication Figures (Figs. 1–5)

All five publication plates (`.svg`, 300-DPI `.png`, and `manifest.json` with input SHA256 hashes) reproduce deterministically from the archived tables in `results/`:

```bash
python scripts/36_render_publication_figures.py
```

## Datasets and Access

This repository does not redistribute raw third-party pathology slides or spatial transcriptomics count matrices. Public source datasets used in the study include:

- **Visium HD Colorectal Cancer (Oliveira P1 / P2 & 10x FFPE CRC / 11 mm TMA)**: 10x Genomics public Visium HD datasets and GEO (`GSM8594567`, `GSM8594568`).
- **Xenium Breast & Lung Cancer**: 10x Genomics public FFPE Xenium datasets (`Breast Rep1`, `Breast Rep2`, `Lung`).
- **Spot-Level Benchmarks (83 slides, 39 donors)**: `STNet` (He et al., *Nature Biomedical Engineering*, 2020), `HER2ST`, `P08`, and `Meylan` ccRCC cohorts.
- **Frozen Histology Foundation Models**: `Midnight` and `Phikon-v2` (Filiot et al., 2024).

See [`DATA_MANIFEST.json`](DATA_MANIFEST.json) for dataset identifiers and cache schemas.

## Contact & Citation

- **Corresponding Author**: Shenyi Fang (`fangshenyi@zcmu.edu.cn`), The First Affiliated Hospital of Zhejiang Chinese Medical University (Zhejiang Provincial Hospital of Chinese Medicine), Hangzhou, China.
- **Co-authors**: Chenrui Xu (Fudan University), Caoyi Si (Nanjing University of Aeronautics and Astronautics).

If you use this codebase or benchmark artifacts in your research, please cite:

```bibtex
@article{fang2026allocst,
  title   = {AllocST separates expression abundance from spatial allocation in histology},
  author  = {Fang, Shenyi and Xu, Chenrui and Si, Caoyi},
  year    = {2026},
  note    = {Submitted to IEEE Transactions on Medical Imaging}
}
```
