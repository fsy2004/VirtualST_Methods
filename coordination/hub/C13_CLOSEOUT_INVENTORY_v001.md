# C13 closeout inventory

Recorded 2026-09-26 Asia/Shanghai. Owner: `/root/c13_closeout_inventory` (bounded Luna audit; independent runtime telemetry unavailable). This inventory supports D075 closeout only. C13 remains closed at the mandatory primary-scale entry with gate `UNCERTAIN/computationally infeasible`; there was no initial target-effect pass. C14 files and work were excluded.

## Findings

The implementation result report and JSON resolve. Their current sizes and SHA-256 values are 7,053 bytes / `551d485ccfd75cfdaaf6bc39b3130f7dae9ac0db09ac1d908164bad8cf9d2382` and 5,254 bytes / `a017319adc8c0f074eb4f472d2dbd667f9efe3b26c0ad6aeff97c64b9f78d366`. Both registered C13 result JSON files match the hashes in the implementation JSON and execution ledger: the m16 result is `d88b80c739659e86e06ac3b4a235cccfc1692c64a68b43127fc4c160a4238618`; the m32 result is `51a63ead28e60e2edc7a92556a2a613d01a898a80a743322db717dc71b053d94`. The source freeze, config, deterministic-attempt ledger and accepted preflight also match their recorded hashes.

The report says stdout/stderr are retained in `experiments/C13_REPORT_PLANNING/`; direct path checks confirm all four files are present and match the external-wall receipt paths. The m16 stdout is 210 bytes (`9aebf606d3956edc1f3bfdc702110bd6018278abd511dc1d2ee211c825ccc610`), its stderr is empty (0 bytes; SHA-256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`), the m32 stdout is 132 bytes (`921153297739c840a5e305f158ab24efba3451c184a46d54e9f169a0e964cc54`), and its stderr is empty with the same empty-file hash. No C13-named logs were found under `work/`.

All referenced inputs and review records resolve, including the m16 native NPZ and reference JSON under the prior C12 experiment directory, the m32 native/options NPZs, both hub release records, both native replay receipts, the final source-acceptance record and its independent-review hash. The current C13 source/config/test dependencies match the frozen hashes. The bounded experiment folder contains 24 files totaling 944,748 bytes. The complete path/size/hash inventory and dependency notes are in the paired JSON.

## Recoverable cleanup candidates

Five C13 Python 3.12 bytecode caches under `src/__pycache__/` and `tests/__pycache__/` total 114,046 bytes. Their corresponding source files exist and are hash-recorded in the JSON; these caches can be regenerated from those sources. They are the only cleanup candidates found. If root chooses to clean them, use a recoverable move that preserves each original relative path and verifies the recorded hash. No move or deletion was performed in this audit.

| Candidate path | Bytes | SHA-256 | Retained source dependency |
|---|---:|---|---|
| `src/__pycache__/c13_common_preparation.cpython-312.pyc` | 20,472 | `52b09b13461a8abd9bfcb8e02f3025840399df781754991b94e6be546aa810fa` | `src/c13_common_preparation.py` |
| `src/__pycache__/c13_report_planner.cpython-312.pyc` | 31,618 | `58597e7e56b4b7d552de7e24732a65221d0cea82ac58436b2df3245a2770db92` | `src/c13_report_planner.py` |
| `src/__pycache__/run_c13_report_planner.cpython-312.pyc` | 36,423 | `86b9a1fa38ac9728cc816236fb3cd34f5915ec119d1262d49c325a2aa307a200` | `src/run_c13_report_planner.py` |
| `tests/__pycache__/test_c13_common_preparation.cpython-312.pyc` | 11,981 | `520cb26b253ea9a9d540ce3703e1cc1a42b76f9841c59d0e6e789d5fc11d6a97` | `tests/test_c13_common_preparation.py` |
| `tests/__pycache__/test_c13_report_planner.cpython-312.pyc` | 13,552 | `f81c1a92b91fb17947d315f890a64cd2cf1f4850941676ec7e2229046b022996` | `tests/test_c13_report_planner.py` |

Retain all C13 experiment artifacts: both result JSONs, native/options arrays, frozen source snapshot, both successful and failed preflight evidence, deterministic attempts, execution and wall receipts, and all four per-attempt logs. The two zero-byte stderr files share a hash because both are empty; their separate run-specific paths remain part of the receipts. No missing path or hash discrepancy was found in the checked C13 closure.

## Audit boundary

This was a read-only SHA-256/size/path audit except for writing this owned report pair. No source, core, result, raw array or C14 file was written; no import, test, experiment, network, Git, move or deletion action was performed.