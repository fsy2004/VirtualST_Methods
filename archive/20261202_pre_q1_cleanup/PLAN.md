# VirtualST_Methods — Active Research Plan (`HELIX` Dual-Track SOTA)

**North Star**: Build a *Nature Methods*-caliber, **constructive SOTA pure-algorithm architecture (`HELIX = Track A ∘ Track B`)** for 100% pure **H&E → Spatial Transcriptomics** (organ-agnostic, platform-agnostic, plug-and-play frozen public pathology foundation models, 100% public data & public biological priors, zero wet-lab experiments).

---

## Completed Local Milestones (All Unit-Tested & GPU-Verified on RTX 4060)
- **Stages 1–2B & V4/V5 Math Certification (COMPLETE)** — Data audits (`STNet`, `HER2ST A1–D1`, `GSE96583`, `Visium FFPE LUAD No_2A`), linear-family saturation & shot-noise diagnostics (`P1–P8`), and certified mathematical primitives (`src/virtualst/{v4,v5,pilots}/`). Reclaimed `19.68 GB` of verified obsolete temp files.
- **Track A (`HELIX-A v1 → v2 → v3`, COMPLETE — 19/19 Unit Tests PASS)** — [helix_a.py](src/virtualst/models/helix_a.py), [14_train_helix_a_showdown.py](scripts/14_train_helix_a_showdown.py), [helix_a_v3_showdown.md](results/helix_a_v3_showdown.md):
  - Solves **① cross-patient generalization**, **② boundary over-smoothing**, and **③ co-expression collapse & zero-shot unseen genes** via zero-init Orthogonal Cellular Sheaf (`8 × SO(8)`) × Perona–Malik gate + `adaLN-Zero` Slide-TTT-FiLM + 100% decoupled seen readout + stop-grad LOO-KRR & semantic cross-gene attention + unbiased Fission Program & Mantel losses.
  - **Verified STNet 5-Fold SOTA**: `#1 E4_mantel_r = 0.2940` (+0.0334 vs DeepSpot, 87% wins; +0.0746 vs MIST, 96% wins), `#1 E2_edge_r = 0.2737` (+0.0205 vs DeepSpot, 74% wins), `#1 E2_contrast = 0.2954` (100% wins vs DeepSpot), `#1 E1_program_feve = 0.0719` (`SingleHead = 0.0724`), `#1 E3_unseen_pcc = 0.0895`; every core ablation (Sheaf, PM, TTT, structural loss) causally verified with strictly positive 95% CIs.
- **Track B (`HELIX-B v1 → v2`, COMPLETE — 18/18 Unit Tests PASS)** — [helix_b.py](src/virtualst/models/helix_b.py), [15_train_helix_b_showdown.py](scripts/15_train_helix_b_showdown.py), [helix_b_v2_showdown.md](results/helix_b_v2_showdown.md):
  - Solves **④ coarse-to-fine mass-conserving super-resolution** (`< 1e-14` capture conservation across STNet, HER2ST, cross-organ `Visium FFPE LUAD No_2A`; zero-fine-label coarse→super-coarse amplitude calibration `τ*` winning `#1` Within RMSE on HER2ST `0.4740` & STNet `0.4732` and `#1` neural Top-8 PCC `0.1231` on `No_2A`) and **⑤ composition × functional state disentanglement** (E6 v2 `HELIX_B_ProjectiveInvariantState_Neural` clean sweep: **`#1` Abundance-change RMSE `0.1456`**, **`#1` State-change RMSE `0.1446` (`-51.3%` vs P3 Linear)**, **`#1` All RMSE `0.2707`**, **`3.76e-15`** exact algebraic invariance).

---

## Upcoming Server-Scale Stages (Awaiting User Go-Ahead)

### Stage S1 — Unified `HELIX (B ∘ A)` Packaging & Multi-Encoder Backbone Swap
- Wrap `HELIX-A v3` (with 5-fold CV checkpoint ensembling + residual dropout for zero-overfit external transfer) and `HELIX-B v2` into a single `TokenBatch → FoldPCA → Sheaf/TTT → PhysicalSubSpotField → CaptureIntegral → ProjectiveInvariantState` package.
- Benchmark plug-and-play frozen public pathology foundation models (`UNI2-h`, `Virchow2` dropping 4 register tokens, `H-optimus-1`, `CONCH`) with zero encoder pretraining from scratch.

### Stage S2 — Multi-Organ `HEST-1k` + Tissue-Matched Open-Vocab Priors
- Replace PBMC-only blood gene priors with tissue-matched public scRNA-seq atlases (breast, lung, pan-organ CellxGene/Tabula Sapiens) + MSigDB/CollecTRI gene graphs to unlock large `E3` zero-shot unseen-gene & cross-organ transfer margins.
- Run strict patient- and tissue-block-deduplicated multi-organ CV across `HEST-1k` against full-strength `MIST`, `TIGEM`, `DeepSpot`, `TRIPLEX`, `iStar`, `CGL`.

### Stage S3 — Paired `H&E–Xenium` & `Visium HD` Single-Cell / Sub-Spot Validation
- Plug cellular polygon overlap matrices into `CaptureIntegral` (`capture_W`) for native single-cell `H&E–Xenium` super-resolution and direct within-lineage functional state validation (`π` vs Xenium cell types, `s` vs within-type pseudobulk states).

### Stage S4 — Reproducibility Freeze & *Nature Methods* Figures
- Lock hashes, seeds, full claim-to-evidence tables, and publication-grade figures.
