# Sampling session runtime repair v002

2026-10-17. Scope: only `query_sampling_v001/real_adapter.py` and
`test_real_adapter.py`, plus this new evidence prefix and the corresponding
ignored work prefix. No new agent, actual invocation, refit, old83-suite rerun,
canonical/index/Git change or old-output rewrite was performed.

## Actual failure retained

The hub's one actual config4ba3ed3265a68d712552d1b531e5e303edd7c4561b33dda8668bc05645fa6263
failed the300s E1 sparse-prediction stage after316.6279944s. The saved failure
reports five returned objects/six components/four closed solves/zero optimizer
updates, H seal and one E1 decode, without persisted case predictions or efficacy
results. That invocation is immutable and is not retried or silently repinned.

## Measured root cause

A bounded private harness created NEW native integer six-gene gzip rows,
geometry-only padded-SRS requests and three JSON control files in owned ignored
work. It did not load real counts/features, fit a model, compute efficacy, or
call a real release. Every observation used the actual `_RetrospectiveCase`
request/EndpointCounts path. Import/setup, geometry compilation and invented
gzip decoding are outside the reported request-batch wall/CPU boundary.

Before the fix, cProfile500 session verifications took3.302s:2,000 `_session_stat`
calls accumulated3.298s;2,000 `_no_links` calls3.201s;4,000 `Path.resolve` calls
2.287s and8,000 `nt._getfinalpathname` calls1.884s. Thus repeated ancestry/path
resolution occupied about97% of measured guard time. Ten verifications repeated
`_no_links`40times. This is direct source/runtime evidence for the hot work,
not an inference from the scientific outcome.

| Invented request batch | Before | After |
|---|---:|---:|
| 900requests wall seconds | 9.1942035 | 0.9697866 |
| 900requests CPU seconds | 1.28125 | 0.359375 |
| cProfile500 session verifies, seconds | 3.302 | 0.109 |
| Repeated `_no_links`/10 verifies | 40 | 0 |

One after-fix representative-size batch contained48 invented complete tiles,
43,200 requests and86,400 session verifications. It took39.8668621s wall and
6.03125s CPU. This measures request preparation plus isolated sparse retrieval,
not the full prediction/362-column regression/scoring pipeline. The bounded
900-request ratio is about9.48x in this single measured comparison; it is not a
scientific gain, stable cross-machine guarantee or proof of real300s compliance.

## Repair and integrity boundary

Capture retains full `_no_links` ancestry validation for all four exact control
paths. Sparse verification now calls direct `Path.lstat` once on each frozen
path: output directory, lease, invocation marker and seal receipt. It rejects
symlinks/reparse flags, wrong types, empty control files, and changed identities.
Directory device/inode must remain stable; each file additionally retains exact
size/mtime/ctime. Claimed and consumed invocation state remains mandatory.
Normal output growth remains permitted.

Parent traversal/resolution is reused after capture rather than repeated per
observation. Full release/barrier byte checks at release, held-open, case
prediction persistence and scoring remain unchanged. The exported integrity
policy and module text explicitly disclose this boundary. Between those full
checks this is a point-in-time private-session guard, not protection against
arbitrary external ancestor or timestamp-preserving adversarial races.

## Verification and limits

The new regression genuinely FAILED on the executed adapter because sparse
verification called `_no_links` after capture. It now requires zero subsequent
ancestry/resolve calls AND exactly four no-follow checks. All14 affected adapter/
session tests passed in9.5584428s (9.558s unittest). These include file byte edits,
missing/control-directory replacements, reparse flags despite matching identity,
claim/start/output identity, legitimate output growth, preserved capture rejection,
existing sparse-input/one-attempt constraints and full evaluation model-tamper
checks. Existing adapter fixture setup uses only invented H/PCA preparation;
no real scientific fit is involved. The harness redirects all fixture output
into the NEW runtime_fix_v002 work tree.

Pin verification found zero changes in the76 required unchanged live pins,
including all53 older method files, and in both34-file and32-file executed
archives. Failed actual_run01 filenames/sizes/mtime metadata and failure SHA
are unchanged. Only failure/resource metadata was read; no actual count,
embedding or field array was decoded. Full profiling, red/green
evidence, source/test hashes and the scoped diff accompany completion.json.

The historical science ledger remains8 real invocations/40 objects,1540AdamW
updates+100Armijo steps+16Frank-Wolfe expansions. No efficacy result is available
for the failed sampling invocation. The actual runtime ceiling has NOT been
revalidated. Any subsequent scientific object/card remains the hub's work;
this repair never authorizes retrying the failed invocation.
