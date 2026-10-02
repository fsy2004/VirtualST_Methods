# D141 computational repair1: literal metadata feature rule

**Versioned code-only repair COMPLETE/FROZEN, numerical behavior UNVERIFIED.** Root allocated the first of two shared computational repairs in `COMPUTATIONAL_REPAIR1_RELEASE_v001.json`, SHA256 `d205ff9c5d0890324ce5fbf9ffdb9b50ba0234ab1150a906c22cd775ca6017de`. This author owns only NEW `src/m1_aligned_relation_v2.py` and this report pair. All v1 source/tests/reports/executed attempt/log bytes remain unchanged. No new conceptual revision, feature/menu/seed/target/control/tolerance change is proposed.

## Exact implementation mismatch and authority

Original `LANE_A_ORIGINAL_v001.md` lines66-73 first standardizes768 embedding columns, drops exactly zero-scale embedding columns, then appends frozen depth/anchor/tumor/stroma metadata and scales nonconstant metadata. Original JSON line70 explicitly states "Drop exactly zero-scale embeddings. Append ... and scale nonconstant metadata". Sole revision MD line29 explicitly states "Drop only exactly zero-scale embedding columns" and preserves the original metadata convention; JSON line85 repeats it. Revision MD line31 keeps the same eight-by-d PCG64seed42 projection definition.

Frozen v1 source lines248-256 concatenated embeddings plus all4 metadata before computing its global keep=variance!=0 rule. Thus it also removed constant metadata. Constant anchor/tumor/stroma/depth is allowed by the image contract. Removing an appended constant changes d, the1/sqrt(d) normalization and C-row-major random-stream row offsets; a retained nonzero constant also contributes a tanh input offset. Keeping the same seed/8width/28coefficients does not guarantee representational equivalence. This is an implementation mismatch, not evidence of efficacy or a change to the sole alignment revision.

The original constant-metadata numerical convention was not separately fully explicit. Root's repair release concretizes its append-and-scale-only-nonconstant wording: retain all four metadata; apply the existing F center/scale only when their variance is nonzero; constant metadata remains raw, using transform mean0/scale1. No empirical outcome informed this convention.

## Minimal v2 source delta

v2 is an exact text copy of v1 except one feature-rule hunk. v2 lines251-257 are:

```python
# Repair1: only zero embedding columns are dropped; append all metadata.
keep = np.concatenate((variance[:768] != 0, np.ones(4, dtype=bool)))
scale = np.sqrt(variance)
# Scale only nonconstant metadata; constant metadata remains raw.
constant_metadata = np.flatnonzero(variance[768:] == 0) + 768
mean[constant_metadata] = 0.
scale[constant_metadata] = 1.
```

The following existing d=int(keep.sum()), R=Generator(PCG64(42)).standard_normal((8,d)) and division by sqrt(d) remain unchanged in code and now use the corrected dimension. The same corrected nuisance map is shared by baseline, candidate and all three fresh controls. Embedding drops remain exact, with no tolerance. Feature order remains embeddings then depth/anchor/tumor/stroma; nonconstant metadata uses the same F patient-equal ALL-image moments as before. No other source algorithm changed.

The retained four metadata channels imply d>=4 under this repaired contract. The historical d=0 branch remains untouched as unreachable defensive code, so the repair stays confined to the authorized hunk. Nothing invokes or validates that branch as a corrected scientific case.

## Historical checks and new verification boundary

The original v1 author invocation remains EXIT0 for its executed version:12 callbacks/2 oracles/0 numerical repairs. It did not establish conformance to the literal metadata feature rule. Its test lines164-168 require R[8,0] and a zero-dimensional slope baseline for constant embeddings plus constant metadata; these assertions are invalid for the literal retained-four interpretation. Its main fixture expectations R[8,5] and baseline dimension10 likewise depend on dropped constant metadata and are not v2 verification. The frozen test file is preserved, not rerun or silently rewritten.

For v2 this author performed only text copying, the prescribed one-hunk replacement, a read-only source diff and opaque byte identities. Actual new learner imports, scientific arrays, fit/mock callbacks, linear-solve oracles, tests/compilation, forwards, RESOURCE invocations and real payload actions are all0. No v2 PASS or corrected numerical certificate is claimed. Root's one future five-fit generic RESOURCE and the independent reviewer's remaining eight callbacks/two oracles must validate the corrected feature rule and source. Author callbacks/oracles remain exhausted.

`git diff --no-index` displays exactly the expected one hunk around v1 line248, with one old keep line replaced and six new lines added around the unchanged scale line. Native v2 bytes are36380; SHA256 `67a150f487ff5e55724cb6ce81216ff51b23e2cf7c18c99d03968750af96edc0`. Native v1 stays36082B/SHA256 `8659471cdb0e64db94ac60f0e3504d0e3aa28b3085070b5ef58b6c5a81d35594`. Exact source/report/authority/historical pins are in the paired JSON. Git's CRLF warning is prospective; this action wrote native UTF-8 without BOM using the same source text/newline bytes, and did not mutate v1 or stage/commit anything.

The entire mandate/current PLAN4.77 had just been separately reread untruncated for the read-only mismatch clarification; operative current plan/state and the entire versioned repair release were rechecked for this dependent correction. The root recoveryv105 receipt is cited by the release, not claimed as an author full read. Root owns all integration/core/Git/runner/resource/card work. Source acceptance and scientific utility remain UNKNOWN/PENDING; all historical failures/closed budgets/population and scope limits persist. Shared repair1 is now implemented code-only; one shared slot remains under root allocation. Pending author writes are0 after final report-pair freeze.
