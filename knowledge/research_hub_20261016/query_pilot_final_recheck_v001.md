# Independent focused SOURCE recheck

Start UTC: 2026-10-16T18:01:06.4492253Z

Scope: original four findings, preserved mean-row/tamper regressions, and production release/adapter/CLI path. Source-only; no existing numeric payload reads or scientific fit. Full suite is not rerun by this reviewer.

## Start reviewed pins

| Path | Bytes | SHA256 |
|---|---:|---|
| src/virtualst/method_construction_20261016/query_pilot_v001/__init__.py | 84 | 3c4522e91170811b83a0482af52bfb0f4d2556b2647475e068db9d5cefcd2e57 |
| src/virtualst/method_construction_20261016/query_pilot_v001/__main__.py | 2219 | b16d1fbfe887b36168067913eb4681784d2bbcbe53f833ac49edc3d4d63ff5ee |
| src/virtualst/method_construction_20261016/query_pilot_v001/barrier.py | 14514 | d2bd639ffbdf8d154f7529921f485dd13f2a8fa4891c7fe4d3c72cb10996bf43 |
| src/virtualst/method_construction_20261016/query_pilot_v001/contract.py | 22427 | cac0c94ff4681f7a12dcd6fa7fadc1b8e7afeb666ab02d29b5bae3350e43bb99 |
| src/virtualst/method_construction_20261016/query_pilot_v001/learning.py | 28356 | eaf81fac4df26f5520877b3e4904fa042fa566b24a64ce6bdbfb346c0fe6eae0 |
| src/virtualst/method_construction_20261016/query_pilot_v001/metrics.py | 13111 | d781bf6652ac3d935315ac9b99f9e5ef7c484625894bf7a97ccd33e2f785c207 |
| src/virtualst/method_construction_20261016/query_pilot_v001/real_adapter.py | 12852 | edf4c555d1f1b5c0cb865ff453be72fe805d48f9cfaafa004a30de9b83b2106f |
| src/virtualst/method_construction_20261016/query_pilot_v001/release.py | 23106 | 9ddf1b9afe4a551a7335c3e7cc376268170df8c11895d65ce44e9067a097a016 |
| src/virtualst/method_construction_20261016/query_pilot_v001/runner.py | 36951 | db1a953ad8228cb0869f7470e389f09005f0e84e95764efe8993e69a52447f63 |
| tests/method_construction_20261016/query_pilot_v001/__init__.py | 72 | 312875da5989f145017dc674be77864f7094dbb921bc31c43c27bea7532fb070 |
| tests/method_construction_20261016/query_pilot_v001/test_actual_runner.py | 5532 | 3d443b57fc29c6923a1ac11094a2022e0d060a4d40a2b8f1c0b359505299a540 |
| tests/method_construction_20261016/query_pilot_v001/test_barrier.py | 9994 | 54023d004dd7967b67c12263cf92eb1ebcebd83263734e5f0fdeee7cdc8b5c48 |
| tests/method_construction_20261016/query_pilot_v001/test_cli.py | 1869 | 50aa0fd5168b9d96af0bc878d7185409ccaa31a172901e5b8b634f66fd739923 |
| tests/method_construction_20261016/query_pilot_v001/test_contract.py | 12751 | e809eb67e89e30064144f4f11324352c4b00031292b9957bee556b2e1226e33f |
| tests/method_construction_20261016/query_pilot_v001/test_learning.py | 12875 | 073fa216511ff2f8832d437ccb7e838df44f189fddddedae3255251eb11e2235 |
| tests/method_construction_20261016/query_pilot_v001/test_metrics.py | 10665 | a356f6afb471ef828b87860e78c18fade4252401e2d25cd9b5b11d735869f53f |
| tests/method_construction_20261016/query_pilot_v001/test_real_adapter.py | 16258 | ff8417c6f1c0b9cdfeccb0fa8abeca68f970db62c705a6f3de4549049e62e0b9 |
| tests/method_construction_20261016/query_pilot_v001/test_release.py | 16952 | fcd5ecea42cfc2d3fae814578a3afc87c3e6399ec361648692f5a2076ffd5268 |
| tests/method_construction_20261016/query_pilot_v001/test_runner.py | 15710 | 34bb095c36dde5120d7a02426f4cced31d5742450b2990d9e44eba6d1afee69a |
| protocols/method_construction_20261016/query_pilot_v001/DRAFT.md | 23515 | 9362fcffc95a478e92e433628e3ed5264779950ac56384b63224dd8e4e964157 |

## Recheck conclusion

No scoped material finding remains on the stable reviewed source snapshot. This is an independent SOURCE recheck, not scientific validation, real-input verification, or a run release.

### Original findings and retained regressions

- Known-source isolation: runner.py:194-218 rejects repeated fitting keys, repeated evaluation keys, and any known fit/eval overlap at _run_pilot entry, before fitting_count_loading; test_runner.py:184-193 changes image AND coverage source identities consistently and asserts zero provider calls.
- Final result budgets: runner.py:304-344 stabilizes the self-inclusive result byte count, reserves 256 KiB failure evidence, flushes/fsyncs the pending file, and checks the total wall/storage caps after the pending and committed writes. Only files created by this invocation are removed on finalization failure. test_runner.py:209-251 preserves storage, both final-write wall boundaries, and exclusive-open ownership regressions. Final cost figures are explicitly a pre-final-write snapshot, not an asserted full interpreter-to-exit measurement.
- Completed fitting work: runner.py:151-168 calls on_complete before the post-stage check; projection/head/ridge callbacks record returned objects and accepted updates at runner.py:424-452,483-491. Failure ledgers preserve completed work. test_runner.py:195-207 and test_actual_runner.py:87-103 cover a returned head followed by a cap failure. A thrown fit without a returned object retains explicit unknown partial operations/updates, rather than inventing zero completed suboperations.
- Barrier assertions: test_barrier.py:126-154 requires four actual returns and eight artifact verification events, ordered seal < preverify < provider start < postverify < return. barrier.py:280-304 retains both checks around every provider.
- Preserved earlier regressions: runner.py:397-420 fixes mean native rows from declared coverage and rejects any missing declared row BEFORE PCA; test_runner.py:162-167 covers the already-ineligible-ROI case. barrier.py:295-302 and runner.py:526,544 retain post-final-provider protection; test_runner.py:155-160 rewrites final-provider predictions plus refreshed self-hashes and still requires rejection.

### Production path traced

- __main__.py:11-24 remains inert for default/help or incomplete arguments. Complete CLI action starts wall time after argument parsing and before verifier import, then verifies and exclusively claims output before numeric imports (__main__.py:27-36). run_actual_pilot records this inherited boundary, or its separate direct-Python-API-entry boundary (runner.py:359-385). Interpreter startup and prior direct-API caller work are explicitly excluded.
- release.py:409-502 requires actual_scientific, the exact approved root-config SHA, fixed options/roles/genes/query/arms, the exact static local import closure including parent initializers, and all 23 distinct operational input pins. Config/source/input/lease checks occur before intake. A1 has no count pin (release.py:473-475). claim_output/begin_invocation are exclusive and one-use (release.py:353-406); invocation failure is not a retry path.
- real_adapter.py:245-277 loads H plus the provided catalogue only. Selection integrality and cached IDs are checked against the source selection through real_adapter.py:60-88 and cohort.py:179-237. Count coverage is constructed from approved metadata without gzip/count-array probes. B-D values remain lazy; real_adapter.py:183-192 excludes every other role and consumes one attempt per case.
- E-H decoding is reachable only through a typed, exact-output-root, already sealed six-model/48-field barrier (real_adapter.py:200-234). The engine persists its actual six model bundles and 48 fields before binding it (runner.py:493-525). Both provider and outer gate verify persisted bytes pre/post; A1 RNA has no provider path. Metadata/header/row sets are checked inside the permitted provider before exact-ID/gene loading (real_adapter.py:91-180; data.py:57-131).
- Actual production fit/update counters are selected by actual_scientific at runner.py:174-191, with seven returned objects/ten learned components on a complete invocation. Actual-format tests bind an explicit fresh fixture_root; output carries invented_disk_fixture and scientific_evidence=false (runner.py:548-552; test_actual_runner.py:72-85). Fixture data are created from invented constants/RNG and never copied from existing scientific payloads (test_real_adapter.py:45-99).

## Evidence reused; no suite rerun

Read the final wrapper, actual final log tail, summary and completion receipt. The wrapper records 88 tests, zero failures/errors/skips; unittest 54.399 s and wrapper 55.30412609999985 s. All 20 current source/test/DRAFT pins match the final summary and receipt. The recorded wrapper before/after checks report those 20 and the prior frozen 28 unchanged. The hub separately verified all 48 summary pins; this reviewer did not repeat unrelated frozen-packet scans. All 19 current local source-closure pins also match the completion receipt using small-text-only hashes.

### Evidence pins

| Path | Bytes | SHA256 |
|---|---:|---|
| knowledge/method_construction_20261016/query_pilot_v001/completion_v001.json | 14305 | cde0d5c48e45dc161fd8b31f492a93bfc831f6484378e6d0887faf6dac8ed482 |
| work/method_construction_20261016/query_pilot_v001/final_check_v009.py | 2669 | cd801ca1b66767c31088fd6d3a823f169275ed5e609c4fbed269fae75ffba0c3 |
| work/method_construction_20261016/query_pilot_v001/final_suite_v009.log | 15019 | c692c6986f599b5e15dea94224942763a97c3da4d515695d139dcd3af547e1f3 |
| work/method_construction_20261016/query_pilot_v001/final_suite_summary_v009.json | 10742 | 69d309e2d8fd816077365e8bb89eb126dc2268fab67346d5ce0248d48c374929 |

## End reviewed pins

End UTC: 2026-10-16T18:04:52.9584924Z

Every end pin below matches the corresponding start pin. The full start/end 20-file snapshot matches the worker final-test snapshot; 9 pilot Python code files are included.

| Path | Bytes | SHA256 |
|---|---:|---|
| protocols/method_construction_20261016/query_pilot_v001/DRAFT.md | 23515 | 9362fcffc95a478e92e433628e3ed5264779950ac56384b63224dd8e4e964157 |
| src/virtualst/method_construction_20261016/query_pilot_v001/__init__.py | 84 | 3c4522e91170811b83a0482af52bfb0f4d2556b2647475e068db9d5cefcd2e57 |
| src/virtualst/method_construction_20261016/query_pilot_v001/__main__.py | 2219 | b16d1fbfe887b36168067913eb4681784d2bbcbe53f833ac49edc3d4d63ff5ee |
| src/virtualst/method_construction_20261016/query_pilot_v001/barrier.py | 14514 | d2bd639ffbdf8d154f7529921f485dd13f2a8fa4891c7fe4d3c72cb10996bf43 |
| src/virtualst/method_construction_20261016/query_pilot_v001/contract.py | 22427 | cac0c94ff4681f7a12dcd6fa7fadc1b8e7afeb666ab02d29b5bae3350e43bb99 |
| src/virtualst/method_construction_20261016/query_pilot_v001/learning.py | 28356 | eaf81fac4df26f5520877b3e4904fa042fa566b24a64ce6bdbfb346c0fe6eae0 |
| src/virtualst/method_construction_20261016/query_pilot_v001/metrics.py | 13111 | d781bf6652ac3d935315ac9b99f9e5ef7c484625894bf7a97ccd33e2f785c207 |
| src/virtualst/method_construction_20261016/query_pilot_v001/real_adapter.py | 12852 | edf4c555d1f1b5c0cb865ff453be72fe805d48f9cfaafa004a30de9b83b2106f |
| src/virtualst/method_construction_20261016/query_pilot_v001/release.py | 23106 | 9ddf1b9afe4a551a7335c3e7cc376268170df8c11895d65ce44e9067a097a016 |
| src/virtualst/method_construction_20261016/query_pilot_v001/runner.py | 36951 | db1a953ad8228cb0869f7470e389f09005f0e84e95764efe8993e69a52447f63 |
| tests/method_construction_20261016/query_pilot_v001/__init__.py | 72 | 312875da5989f145017dc674be77864f7094dbb921bc31c43c27bea7532fb070 |
| tests/method_construction_20261016/query_pilot_v001/test_actual_runner.py | 5532 | 3d443b57fc29c6923a1ac11094a2022e0d060a4d40a2b8f1c0b359505299a540 |
| tests/method_construction_20261016/query_pilot_v001/test_barrier.py | 9994 | 54023d004dd7967b67c12263cf92eb1ebcebd83263734e5f0fdeee7cdc8b5c48 |
| tests/method_construction_20261016/query_pilot_v001/test_cli.py | 1869 | 50aa0fd5168b9d96af0bc878d7185409ccaa31a172901e5b8b634f66fd739923 |
| tests/method_construction_20261016/query_pilot_v001/test_contract.py | 12751 | e809eb67e89e30064144f4f11324352c4b00031292b9957bee556b2e1226e33f |
| tests/method_construction_20261016/query_pilot_v001/test_learning.py | 12875 | 073fa216511ff2f8832d437ccb7e838df44f189fddddedae3255251eb11e2235 |
| tests/method_construction_20261016/query_pilot_v001/test_metrics.py | 10665 | a356f6afb471ef828b87860e78c18fade4252401e2d25cd9b5b11d735869f53f |
| tests/method_construction_20261016/query_pilot_v001/test_real_adapter.py | 16258 | ff8417c6f1c0b9cdfeccb0fa8abeca68f970db62c705a6f3de4549049e62e0b9 |
| tests/method_construction_20261016/query_pilot_v001/test_release.py | 16952 | fcd5ecea42cfc2d3fae814578a3afc87c3e6399ec361648692f5a2076ffd5268 |
| tests/method_construction_20261016/query_pilot_v001/test_runner.py | 15710 | 34bb095c36dde5120d7a02426f4cced31d5742450b2990d9e44eba6d1afee69a |

## Current 19-file local execution closure pins

The 9 pilot files were directly read. The remaining closure files are pinned dependencies; loader source relevant to native-ID joining was also read. This focused recheck does not re-audit every legacy mathematical implementation.

| Path | Bytes | SHA256 |
|---|---:|---|
| src/virtualst/__init__.py | 83 | 0fc327396ab3f0354861d01834edac0305dcba1aeca4f11b5bb64700a5c9f060 |
| src/virtualst/cohort.py | 15722 | 2717871936f8a41c587f93a4844030b8bdf5815ab65b1b6158278a38827faa02 |
| src/virtualst/data.py | 8307 | fb95273be3feb02a1f6f150148cd3a22e760f182ad9ff64d7c6bb065ba55bc67 |
| src/virtualst/method_construction_20261016/__init__.py | 84 | 968d0e766f1ffb07e8f74cf5598826c1224bbb6baab46b741b1fcf3a12ab14e9 |
| src/virtualst/method_construction_20261016/direct_query/__init__.py | 79 | 7ca0a1d123f2ab11c7af3ef200080f8342acc24ae25d943883385a4d1814ec22 |
| src/virtualst/method_construction_20261016/direct_query/query.py | 22167 | e4af37836fc81d8bc1c7bc45f50922e96b0eeb54bee32a377f73bd76f4fdf326 |
| src/virtualst/method_construction_20261016/direct_query/ridge.py | 19113 | 3cee86c1de40a2c50c4722b0e602acf3b3ea1fe3c1434db84d851abf94c2aa5d |
| src/virtualst/method_construction_20261016/mean_bridge.py | 18989 | d5b7e78048c388c207825a7c182414f47159e91ed21580fd62956b08c5c717b3 |
| src/virtualst/method_construction_20261016/query_pilot_v001/__init__.py | 84 | 3c4522e91170811b83a0482af52bfb0f4d2556b2647475e068db9d5cefcd2e57 |
| src/virtualst/method_construction_20261016/query_pilot_v001/__main__.py | 2219 | b16d1fbfe887b36168067913eb4681784d2bbcbe53f833ac49edc3d4d63ff5ee |
| src/virtualst/method_construction_20261016/query_pilot_v001/barrier.py | 14514 | d2bd639ffbdf8d154f7529921f485dd13f2a8fa4891c7fe4d3c72cb10996bf43 |
| src/virtualst/method_construction_20261016/query_pilot_v001/contract.py | 22427 | cac0c94ff4681f7a12dcd6fa7fadc1b8e7afeb666ab02d29b5bae3350e43bb99 |
| src/virtualst/method_construction_20261016/query_pilot_v001/learning.py | 28356 | eaf81fac4df26f5520877b3e4904fa042fa566b24a64ce6bdbfb346c0fe6eae0 |
| src/virtualst/method_construction_20261016/query_pilot_v001/metrics.py | 13111 | d781bf6652ac3d935315ac9b99f9e5ef7c484625894bf7a97ccd33e2f785c207 |
| src/virtualst/method_construction_20261016/query_pilot_v001/real_adapter.py | 12852 | edf4c555d1f1b5c0cb865ff453be72fe805d48f9cfaafa004a30de9b83b2106f |
| src/virtualst/method_construction_20261016/query_pilot_v001/release.py | 23106 | 9ddf1b9afe4a551a7335c3e7cc376268170df8c11895d65ce44e9067a097a016 |
| src/virtualst/method_construction_20261016/query_pilot_v001/runner.py | 36951 | db1a953ad8228cb0869f7470e389f09005f0e84e95764efe8993e69a52447f63 |
| src/virtualst/method_construction_20261016/training.py | 13824 | db120b8666775afae54c6ad82c71f9e3e33abcd8e8e39578214548ea34395208 |
| src/virtualst/observation.py | 5882 | 119dd3464a6cb2ed4e5bf780cfffe9946f2db0712515bf8cf0c627b0eca2d2e3 |

## Limits

No real count/cache/pixel payload was opened, counted, hashed or decoded. No actual release verifier was called, no actual config was frozen, no scientific fit/run was started, no install/server/download/external contact occurred, and no canonical/index/Git/worker-prefix file was written. Only this ignored report was written. No extra full-suite run or reproduction was needed because this recheck found no material defect requiring demonstration. The inherited not-yet-approved real candidate was not inspected or executed. Known catalogue/QC ancestry, numeric adequacy, model convergence/usefulness and source/patient generalization remain unvalidated by this source review. Point-in-time persisted-byte checks do not establish adversarial filesystem security or scientific H-only provenance.
