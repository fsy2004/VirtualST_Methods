# AutoDL Job 3C dual-model high-resolution feature manifest

Completed seven assay sections with **753,774 footprints**.

Server feature root `/root/autodl-tmp/VirtualST_Methods/work/tmp/job3/highres`.

## Assumptions & Choices

| Item | Choice |
| --- | --- |
| Xenium | 55 µm assay-frame footprints, ≥2 native assay cells. Invert the full 3×3 H&E-to-Xenium map with native 0.2125 µm/px and verify child quadrant reprojection. Breast Rep1 and Rep2 are technical sections from the same donor. |
| Visium HD | 16 µm native bins on CRC and TMA. Oliveira P1/P2 use exact complete 2×2 parents from their supplied native 8 µm lattices. P2 and CRC share byte-identical H&E and the same tissue source, with separate features because their registrations differ. |
| Features | 224×224 inverse-bilinear level-zero H&E sampling in the assay frame. Keep full terminal CLS and seed-42 orthogonal 64-channel spatial sketches at native 16×16 Midnight and 14×14 Phikon grids; BF16 inference, FP16 storage. |

## Extraction receipts

| Section | Footprint µm | Footprints | Peak reserved MiB | Extraction seconds |
| --- | ---: | ---: | ---: | ---: |
| xenium_breast_rep1 | 55 | 11,845 | 16,178 | 45.5 |
| xenium_breast_rep2 | 55 | 8,389 | 16,178 | 35.0 |
| xenium_lung | 55 | 5,910 | 16,178 | 24.3 |
| visium_hd_crc | 16 | 136,954 | 16,178 | 398.4 |
| oliveira_p1 | 16 | 126,050 | 16,178 | 367.3 |
| oliveira_p2 | 16 | 135,822 | 16,178 | 395.8 |
| visium_hd_11mm_tma | 16 | 328,804 | 16,178 | 950.3 |

The JSON records the assay registrations, H&E sources, model revisions and full array shapes.

Telemetry recorded peak usage of 16,855 MiB and mean GPU utilization of 92.3% across 745 three-second samples.
