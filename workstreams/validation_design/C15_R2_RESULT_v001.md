# C15-R2 real fold-0 result receipt

Status: `COMPLETE_FAIL_DESCRIPTIVE` (one released compound invocation, 2026-09-27 Asia/Shanghai). The source lock is `c76470c87638341ac7c10b53a06cc462884eb068b8a0a4fa98311f6dddb81a52`; the root release SHA-256 is `11b7be1fc22b3360aac2d03263d6ae065ef43053f04d1349af60986e0275c50c`. The R2 external attempt SHA-256 is `a3842893d763dc15b0a7bb03a6d864805e3616846ecd7b07501460602a51ea1c`. There was exactly one R2 numerical invocation and no retry.

The one Python child ran all 18 locked literals before fitting: 18 passed, zero failures, errors or skips (`fixture_result_run01.json`, SHA-256 `96d3e58c591e5a783b85247a5e47130fc90db2580db15e6428125217bd6b7b89`). It then completed the frozen fold-0 comparison: four fit/tune patients in 12 sections, five held-out evaluation patients in 14 sections, eight genes and 13 registered questions. The result contains 29,744 function rows over all 26 sections, comprising 13,728 residual and 16,016 held-out evaluation rows. Each role has all eleven arms: candidate, nine scored controls and separately fitted `CANDIDATE_IDENTITY`. The ten-arm `family_loss` summary excludes only the independent identity diagnostic, not its function rows.

The fit checkpoint SHA-256 `a9ab868fe4275c83f767b8fe5bef1433bb17300d943f0e5550a1ae55255b7f89` contains the five fitted model records and independent identity, records `evaluation_truth_opened: false`, and was frozen before evaluation truth. The exclusive evaluation-opened marker SHA-256 `7ab642242ecb327245bfd139d7dd660e9ae8ebe263ed4da45e08e17e81260fac` names that exact checkpoint. Every result hash referenced by `descriptive_summary.json` was recomputed and matched; the summary SHA-256 is `e9536a7c8fc9dc5e45460698e9153437ea8a50e51d1cb67fde0a67bce1e1f035`.

Mean held-out patient loss (lower is better; `C`, `G`, `H` are the card's three fixed target families):

| Arm | C | G | H |
| --- | ---: | ---: | ---: |
| FROZEN_MAIN | 0.416778 | 0.159691 | 0.678343 |
| FROZEN_LOCAL | 0.401576 | 0.170448 | 0.657058 |
| FROZEN_DIRECTED_SMOOTH | 0.417843 | 0.159719 | 0.701788 |
| SYMMETRIC_SPATIAL | 0.417103 | 0.159894 | 0.701869 |
| IMAGE_CONDUCTANCE | 0.416870 | 0.159512 | 0.694142 |
| **C15_RELATION** | **0.424219** | **0.160027** | **0.683832** |
| AFFINE | 0.424076 | 0.160952 | 0.677689 |
| LOCAL_SPATIAL | 0.424164 | 0.160125 | 0.682735 |
| FULL_NATIVE | 0.392405 | 0.165600 | 0.635079 |
| DIRECT_FUNCTIONAL | 0.417050 | 0.177907 | 0.298558 |

The candidate has higher loss than `FROZEN_MAIN` in all three families. The frozen all-family rule therefore reports `FAIL_DESCRIPTIVE`; this is a real method screen result, not an implementation failure. There were no missing required primary questions. The independent candidate identity field agrees to maximum absolute difference `1.3322676295501878e-15`; directed smoother diagnostic maximum difference is zero. The final independent calibration set has `n=0`, so the strict split quantile is positive infinity, all arm releases and useful-effect claims are zero, and effect/risk applicability remains `untestable_in_this_packet`. The screen does not establish useful effect or risk reduction.

The external attempt exited 0 with no resource stop. R2 alone used 6.390625 whole-process CPU seconds and 34.8590394 external wall seconds. Combined immutable R1+R2 charge is 8.234375 CPU seconds and 44.1192588 wall seconds; conservative combined controller-plus-child peak is 305,160,192 bytes. Final counted R1+R2 output is 25,914,385 bytes of the 33,554,432-byte cap. One numerical thread was enforced through OMP, OpenBLAS, MKL, NumExpr, VECLIB and BLIS environment variables. The wrapper accounts for one direct Python child; its source starts no subprocess.

The adapter I/O ledger has 26 section events: 835,379,832 selected mapped count-file bytes, 835,379,832 opaque pre-fit hash-pass bytes, 835,379,832 truth-load hash-pass bytes, 835,376,504 code-derived all-assay normalization traversal bytes and 369,984 panel-gather bytes. These are distinct accounting categories; OS physical reads and page-cache hits were not observed. All original R1 source/output bytes remain frozen. No further C15 numerical invocation is authorized by this card.
