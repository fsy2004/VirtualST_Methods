# C16-R4 implementation result

The sole released R4 run completed its 10/10 literals (one tiny backend solve), 520 scientific gene solves and five nuisance roles, then evaluated the unchanged 14-arm screen. Its frozen decision is **FAIL_DESCRIPTIVE**: the candidate improved G slightly but failed the required strict improvement over the best of 13 genuine controls separately in C and H. This five-patient adaptive development result does not establish calibrated utility, exact-optimizer ranking or independent confirmation. C16-R1/R2/R3 and the diagnostic remain closed; no old fit was reused.

| Family | Candidate normalized MAE | Best genuine control | Control MAE | Candidate minus control |
|---|---:|---|---:|---:|
| C | 0.420276328 | FULL_NATIVE | 0.392405498 | +0.027870830 |
| G | 0.155233658 | COMMON_MEAN_PLUS_NUGGET | 0.155869625 | -0.000635967 |
| H | 0.313178694 | MOMENT_NO_CONDUCTANCE | 0.243463202 | +0.069715493 |

Paired candidate-minus-family-best differences by evaluation patient were:

| Patient | C | G | H |
|---|---:|---:|---:|
| BC23270 | +0.119166 | +0.000962 | +0.142257 |
| BC23944 | -0.002542 | +0.000913 | +0.027792 |
| BC23895 | -0.000174 | +0.001636 | +0.014468 |
| BC23377 | +0.050383 | -0.002951 | +0.044310 |
| BC23903 | -0.027479 | -0.003740 | +0.119750 |

H was worse for the candidate in all five patients. The C magnitude subtable mean was 0.583917905 for the candidate versus 0.529392688 for FULL_NATIVE; the C contrast mean was 0.202087559 versus 0.209755911. These descriptive splits do not identify a biological cause. There were no missing required primary questions. The saved C15 reference contract verified 29,744 fit-plus-evaluation rows with maximum candidate-identity normalized difference 3.60e-15 and zero truth, scale or cost mismatch. The new arms produced 10,816 fit-plus-evaluation rows; 20,384 evaluation rows were scored across 14 arms. Final calibration still has n=0, q=infinity and zero calibrated claims.

The [fit checkpoint](../../experiments/C16_COMMON_MOMENTS_R4/run01/fit_checkpoint.json) was written before the immutable [evaluation-opened marker](../../experiments/C16_COMMON_MOMENTS_R4/run01/evaluation_opened.json). Shared LOPO selected lambda 1 for candidate, expanded direct and common mean plus nugget, and 0.1 for no-conductance. The [journal](../../experiments/C16_COMMON_MOMENTS_R4/run01/solve_journal.jsonl) records 521/521 accepted calls including the tiny fixture: 515 full-status and five approximate-status scientific calls. All accepted calls completed the configured residual, gap, objective mapping, original-objective, epigraph and applicable PSD/tau checks and durable coefficient writes. Approximate calls were three candidate and two no-conductance; the full checkpoint and [descriptive summary](../../experiments/C16_COMMON_MOMENTS_R4/run01/descriptive_summary.json) disclose per-arm counts and worst residual/gap. The largest accepted primal residual was 1.816e-8 and largest scaled primal-dual gap 4.453e-8, both in the candidate arm. These finite-accuracy diagnostics do not certify exact global optimality or make the small G difference robust.

The immutable [source lock](../../experiments/C16_COMMON_MOMENTS_R4/source_lock.json) is ddbf0963ab1188c04180facd54003e873edf8de5173a8fdbf0cf5fd2e2ab2b08 (70 files), accepted by [independent source review](../../coordination/hub/C16_R4_SOURCE_REVIEW_v001.md); the [root release](../../experiments/C16_COMMON_MOMENTS_R4/release_real_run01.json) is 438da571d3e3db4d0d1cb0b5afb4b06144ebf57a22090315c000b4335a1bb785. The [attempt receipt](../../experiments/C16_COMMON_MOMENTS_R4/attempt_001.json) records exit 0, actual interpreter PID 13080 with a grant, no wrapper or resource stop, 10.578125 whole-process CPU seconds, 46.6134792 startup-inclusive wall seconds, conservative combined peak working set 398,635,008 bytes, and 19,931,429 final controller-owned output bytes (below 32 MiB). Root observed completion by 47.592 seconds, an outer-wall upper observation bound rather than exact process runtime. Conservatively accumulated CPU/wall charges are 390.509045/299.1131766 seconds; the wrapper's measured global wall total is 298.1346558 seconds. The [ledger](../../experiments/C16_COMMON_MOMENTS_R4/execution_ledger.json) and [machine-readable result](C16_R4_IMPLEMENTATION_RESULT_v001.json) bind exact hashes and full-precision findings.
