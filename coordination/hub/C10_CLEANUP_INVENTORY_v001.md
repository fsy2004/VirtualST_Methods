# C10 cleanup dependency inventory

Inventory time: 2026-09-25 23:16 Asia/Shanghai. Repository: `C:/Users/fsy/Desktop/VirtualST_Methods`. This is a read-only inventory; no files were moved or deleted. The only relocation candidates below are Python bytecode caches whose source files remain present. The proposed action is optional because the verified safe subset is small (8 files, 183,951 bytes).

## Recovery and scope

I read the full `AGENTS.md`, `USER_RESEARCH_PROMPT.md`, current `PLAN.md` v4.9, `STATE.md`, and decisions D034 and D067. SHA-256 values for those live recovery files are recorded in the JSON companion. The inventory follows D067's recoverable-cleanup authorization and preserves raw data, frozen results, source/configuration/attempt lineage, and hash-bound paths.

Excluded from candidate selection: the active C9 source/tests and `experiments/C9_ORDER_REPORTS/`; the C10 prompt and method outputs; the hub's active `work/start_c9.py`, `work/start_c9c.py`, `work/register_d067.py`, and `work/consolidate_plan_49.py`; and `work/pre_D066_core/`. Their live scopes were identified from current `STATE.md`, the C10/C9 cards, and the hub's ownership message. The worktree has concurrent uncommitted hub and agent changes; this inventory changes only its two assigned files.

## Size snapshot

Sizes are recursive file-byte totals from filesystem metadata. Root-level files are not included in these directory totals.

| Directory | Files | Bytes |
|---|---:|---:|
| `archive/` | 90 | 2,590,640 |
| `coordination/` | 51 | 244,659 |
| `data/` | 1,558 | 3,579,543,192 |
| `experiments/` | 313 | 12,502,109 |
| `literature/` | 93 | 3,073,634 |
| `manifests/` | 73 | 2,514,919 |
| `outputs/` | 51 | 332,090 |
| `protocols/` | 12 | 152,171 |
| `src/` | 68 | 1,349,644 |
| `tests/` | 51 | 623,909 |
| `work/` | 685 | 133,168,645 |
| `workstreams/` | 38 | 482,814 |
| `.git/` | 1,296 | 8,954,193 |

`work/` is about 127 MiB. Its largest reviewed subtrees are `work/r0_acquisition/` (79,530,621 bytes, including partial raw image/count acquisitions) and `work/metadata/` (10,221,022 bytes of dated source/API material). These are not cleanup candidates: the former contains raw acquisition material and the latter preserves dated search/source evidence. Four pre-D snapshots total about 815 KB; the hub specifically protects `work/pre_D066_core/` (206,192 bytes) and now keeps the consolidated plan history in `archive/20260925_plan_history/INDEX.json`.

`data/derived/` totals 2,454,827,839 bytes. `data/derived/R0_counts/` alone is 2,200,987,412 bytes (134 files); it is a registered count cache whose exact location and sidecars are referenced by `manifests/r0_run_config.json`, `experiments/R0_STNET/register_readout.py`, `experiments/N3_COUNT_THINNING/registration.json`, and `manifests/context_recovery_n3_thinning_20260925_01.json`. The thinning registration forbids cache rebuild/modification. Keep this cache and its path-bound reports intact.

## Recoverable bytecode candidates

The project-wide metadata scan found 354 `.pyc` files totaling 7,161,942 bytes. Eight files below (183,951 bytes) have adjacent `.py` source files, no exact `.pyc` filename reference in the bounded current-tree text search, and are outside the currently active C9/C10 source scopes. `.gitignore` already excludes `__pycache__/` and `*.py[cod]`. Each cache can be regenerated locally from its listed source with Python 3.12. If the hub elects to clear these directories, first confirm no active process is using them, then relocate byte-for-byte under `archive/cleanup_20260925/bytecode/` with the original relative paths and a hash index. Do not delete them as part of this inventory.

| Bytecode file (absolute path) | Bytes | Modified (Asia/Shanghai) | SHA-256 | Rebuild source |
|---|---:|---|---|---|
| `C:/Users/fsy/Desktop/VirtualST_Methods/work/b02_benchmarks/__pycache__/UTOPIA_conformal_1649fbd.cpython-312.pyc` | 5,347 | 2026-09-25 02:45:18 | `E87914F3A752F1B2EAE89A6E548EB8A41598D112E3AE3C03A1C35C3F00A162E3` | `C:/Users/fsy/Desktop/VirtualST_Methods/work/b02_benchmarks/UTOPIA_conformal_1649fbd.py` |
| `C:/Users/fsy/Desktop/VirtualST_Methods/experiments/B12_geometry_gate/__pycache__/check_counterexample.cpython-312.pyc` | 8,425 | 2026-09-24 22:46:47 | `90DF915DC8DE64F59E153713EE28838BAF3D51E4E3D6F551F8113C5677E09D39` | `C:/Users/fsy/Desktop/VirtualST_Methods/experiments/B12_geometry_gate/check_counterexample.py` |
| `C:/Users/fsy/Desktop/VirtualST_Methods/experiments/N3_COUNT_THINNING/__pycache__/offline_test.cpython-312.pyc` | 6,193 | 2026-09-25 03:52:55 | `30368E4E5AB1AAB03C80E8E6F971229F370D0EBE5C9795DD182CA25D8A886209` | `C:/Users/fsy/Desktop/VirtualST_Methods/experiments/N3_COUNT_THINNING/offline_test.py` |
| `C:/Users/fsy/Desktop/VirtualST_Methods/experiments/N3_COUNT_THINNING/__pycache__/run_thinning.cpython-312.pyc` | 55,188 | 2026-09-25 03:52:55 | `046AE4A915704C4743FDCD2B4D2ACB733C9D79238EA80CF2D38C1F01CD53790C` | `C:/Users/fsy/Desktop/VirtualST_Methods/experiments/N3_COUNT_THINNING/run_thinning.py` |
| `C:/Users/fsy/Desktop/VirtualST_Methods/experiments/N3_COUNT_THINNING/__pycache__/verify_saved_results.cpython-312.pyc` | 14,007 | 2026-09-25 03:44:04 | `6E2F9A00F45B44E5828EAFE3A3F46A32C144DDC5AF42090C518360888FDA7DEF` | `C:/Users/fsy/Desktop/VirtualST_Methods/experiments/N3_COUNT_THINNING/verify_saved_results.py` |
| `C:/Users/fsy/Desktop/VirtualST_Methods/experiments/N3_METHOD_REVISION/__pycache__/mode_kernel.cpython-312.pyc` | 17,084 | 2026-09-25 11:47:10 | `916D4CC1B150573F66094097C1EA16EFBA0D620B260007A7447F218FD345499B` | `C:/Users/fsy/Desktop/VirtualST_Methods/experiments/N3_METHOD_REVISION/mode_kernel.py` |
| `C:/Users/fsy/Desktop/VirtualST_Methods/experiments/N3_UTOPIA_ARCHIVE_DIRECTORY/__pycache__/inspect_directory.cpython-312.pyc` | 26,926 | 2026-09-25 03:27:49 | `5E1CDBA784E4925D0515225BED146925057C1299DE76E450CC2941CA9EA66C44` | `C:/Users/fsy/Desktop/VirtualST_Methods/experiments/N3_UTOPIA_ARCHIVE_DIRECTORY/inspect_directory.py` |
| `C:/Users/fsy/Desktop/VirtualST_Methods/experiments/R0_STNET/__pycache__/summarize_readout.cpython-312.pyc` | 50,781 | 2026-09-25 01:23:25 | `4D56903C7545B8D87C882D5A111080D52C602EE59234CCD2F70D0F4064FA46DA` | `C:/Users/fsy/Desktop/VirtualST_Methods/experiments/R0_STNET/summarize_readout.py` |

The B12 counterexample, count-thinning result/registration, N3 mechanism code, UTOPIA audit, and R0 reports remain in place; only their generated bytecode appears in this candidate list. The candidate bytes are small, so archival movement improves working-tree tidiness more than disk capacity.

## Retain or defer

| Scope | Size / reference evidence | Recommendation |
|---|---|---|
| `work/b05_resources/__pycache__/fetch_meta.cpython-312.pyc` | 4,339 bytes; its exact path is listed in `manifests/b05_audit.json` | Retain at the recorded path. |
| `src/__pycache__/` and `tests/__pycache__/` | 30 files / 767,880 bytes and 25 files / 409,726 bytes | Excluded with active C9 source/test scopes. |
| `data/runtime/b13_pkgs/timm/**/__pycache__/` | 290 files / 5,796,046 bytes within a 15,187,214-byte vendored runtime package | Defer. Bytecode is rebuildable, but the package is B13-specific runtime material; hub should confirm no reuse or path-bound runtime requirement before moving only the bytecode directories. Keep all `.py` package files. |
| `experiments/N3_METHOD_REVISION/` and `experiments/R0_STNET/` scientific source/reports | The reports and code are referenced by current plans/state and preserve prior evidence | Preserve all source, reports, registrations, attempts and data; candidate applies only to the two `.pyc` files above. |
| `work/r0_acquisition/`, `work/metadata/`, `work/pre_D066_core/`, and `data/derived/R0_counts/` | Raw/partial acquisition, dated source caches, protected core snapshot, and hash/path-bound derived count cache | Retain. |
| C9/C10 active files and generated caches | Active ownership in current `STATE.md` and exact cards | Excluded; re-inventory only after the owners finish and the hub updates state. |

Attempt logs and negative evidence such as `work/b07_tests_full.txt`, `work/b07_feature_io_initial.txt`, and the B12 counterexample/result files remain in their current locations. The old sync receipts and plan-history snapshots are retained where their entry points reference them. No broad raw-file or secret scan was performed; the inventory used filesystem metadata, exact filename/path searches, and scoped SHA-256 on the listed bytecode candidates.

**Outcome:** this inventory identifies one optional low-impact recoverable relocation group, totaling 183,951 bytes. No cleanup has been performed. The hub owns any later path-resolution, active-process check, archive-index creation, and movement decision.
