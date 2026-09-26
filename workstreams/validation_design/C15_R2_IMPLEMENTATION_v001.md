# C15-R2 prospective implementation receipt

Status: `SOURCE_FROZEN_AWAITING_ROOT_RELEASE` (2026-09-27 Asia/Shanghai). This receipt records source construction and static checks only. No R2 fixture or real result has been observed.

R1 is separately closed as `CLOSED_INVALID_IMPLEMENTATION` after three immutable, charged invocations. Its frozen external ledger SHA-256 is `a716d8672894ade22467b63d13b415b67872266da14eaafca8cc6629a8caa853`: 1.84375 whole-process CPU seconds, 9.2602194 external wall seconds, and no evaluation truth opened. R2 does not reset the original combined 200 CPU second, 300 wall second, 512 MiB per-invocation conservative combined working-set, 32 MiB R1+R2 output, or one numerical-thread ceilings.

The separate `src/c15_nativefield_adapter_r2.py` checks canonical ordered gene and spot ID hashes against the exact count metadata and pre-fit section, with section, patient, catalog and support binding. It retains QC file-byte provenance without comparing the QC gene-header file digest to the canonical ID digest. One new literal uses the actual QC JSON list-byte shape and rejects a reversed gene list. The unchanged 17 R1 literals and new literal run first as an exact 18-function standard-library suite. Only 18/18 passes enter the unchanged eleven-arm real body in the same Python child process. The copied R2 wrapper permits one `real/run01` invocation and no retry; it verifies a root release and all source hashes before starting, charges the immutable R1 ledger and R1+R2 outputs, and preserves the fit checkpoint and durable evaluation-opened boundary.

The 18-entry `experiments/C15_REAL_NATIVE_R2/source_lock.json` has SHA-256 `c76470c87638341ac7c10b53a06cc462884eb068b8a0a4fa98311f6dddb81a52`; it includes the unchanged original adapter imported by the relation and old literals. An independent recomputation found zero mismatches. The R2 wrapper passed PowerShell parser inspection. The reviewer has inspected the source delta and is binding this final lock. Scientific Python, fixtures and the real fit have not run in R2.

After the root writes `release_real_run01.json` for this exact lock, invoke once in a fresh process:

```powershell
pwsh.exe -NoProfile -File C:\Users\fsy\Desktop\VirtualST_Methods\experiments\C15_REAL_NATIVE_R2\invoke_c15_native.ps1 -Phase real -Attempt run01
```

The resource accounting observes the fresh controller and one direct Python child. The source starts no subprocesses. OS physical read traffic and page-cache hits are not directly measured; the result's adapter I/O ledger separates selected mapped bytes and code-derived logical traversal.
