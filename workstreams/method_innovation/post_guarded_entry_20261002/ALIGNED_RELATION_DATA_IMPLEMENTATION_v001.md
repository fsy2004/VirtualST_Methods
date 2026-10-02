# Aligned-relation native data adapter v1

Status: FROZEN IMPLEMENTATION; five registered mock callbacks pass and one has a preserved adversarial-fixture expectation error. Independent source acceptance and every real payload remain pending. Scientific utility and current numerical availability are UNKNOWN. Root owns core, cards, integration and Git; this author wrote only the assigned new source/test/report pair and ignored work.

The independent adapter imports NumPy and standard-library modules only. It never imports or invokes an old scientific reader, provider, learner, card validator or experiment. Metadata construction does not open numerical payloads. The root-reported private entry is commit `ef220f28ef9fd024d4c3762b41a12df5004c8092`, tree `70a86f07448c2af585462c7ea8231139d7eec375`, API v011 `5e938e05`; this author did not independently inspect Git or remote state.

## API and new source contract

`build_contract(input_metadata, software_versions)` is pure assembly from the pinned D140 report. `validate_contract(contract, root)` validates opaque declarations without opening source payloads. `AlignedRelationData(root, contract, release=None, ledger=None)` maintains its own source-byte and purpose journal. The optional ledger is a caller-owned dict with `counters` and `events`; `.stats()` returns a detached snapshot.

| Method | Return and information boundary |
|---|---|
| `image(patient)` | Pure mapping: patient; immutable tuple of native IDs; full float embeddings N by768; H&E metadata N by4 in depth/anchor/tumor/stroma order; grid coordinates N by2. No RNA, validity, count presence, library, report operator or query keys. |
| `fit_truth(F_fit)` | Mapping keyed by exactly one of the seven unique inner F6 or eight outer F7 sets, in its canonical order. Each truth has only patient/native IDs/native fraction/valid. Any substituted, unsorted or extraneous F fails before payload access. |
| `tuner_truth(held)` | Explicit distinct tuner-purpose request: B1 for held A1, A1 otherwise. |
| `evaluation_truth(held)` | Explicit distinct outer-evaluation request for held labels. |
| `report(patient)` | Separate patient/operator/frozen availability/full saved observation metadata. It never enters the image object. The caller obtains explicit tuner/evaluation truth before using an observed outcome. |
| `row_field(held)` | Exactly the saved audited outer clipped float64 native field. Source configuration, exact outer role, packet convergence, full field shape/bounds and frozen original source-order lineage are checked. |

The new contract fixes all eight sections, native counts, exact roles, current software, target, source locks, RNA/image/geometry/catalog/operator/observation joins, eight outer ROW packet pairs, and the existing measurement metadata pin. The constructor copies contract/release declarations, so later caller mutation cannot change its boundary. Individual array returns are read-only.

Real payload access requires `release.kind=ALIGNED_RELATION_NEW_CARD_RELEASE_V1` and a separately pinned NEW card. Its data-specific fields are `kind`, `payload_release=true`, `data_contract_sha256`, exact `software_versions`, all `input_locks`, and `source_locks` including this adapter and the three frozen ROW lineage source files. Absence, mismatch or stale locks fail closed. The adapter does not read an old card or live PLAN as a release validator. Synthetic authorization is a distinct kind restricted to the assigned ignored `work/aligned_relation_data_v1/` directory and small synthetic declarations.

## Source arithmetic, native order and reports

The independently written TSV reader consumes the entire published section-specific catalog in source column order. It checks the exact catalog size, unique feature names, both required markers, row width, immutable native ID membership, duplicate count rows, nonnegative integer finite counts, and frozen count-ID presence. It sums each whole row using `values.sum()` before selecting marker columns, matching the frozen reader's denominator reduction. Nonfinite totals or markers and total<=1 produce invalid NaN native fractions; a missing row remains invalid. Count-ID presence never substitutes for measured validity.

The target is literally `reportunits = 5000*(CD3D+TRAC)/total`, followed by `y = reportunits/5000`. The reader does not simplify the floating arithmetic to pair/total, use log1p CP10k, filter support, select favorable values, impute missing labels or recenter a target. Evaluator-only variance preserves the original expression. It compares `a[need] @ reportunits[need]` and `(a[need]**2) @ variance[need]` exactly with saved measured gradient/variance. It does not claim that `5000*(a @ (reportunits/5000))` has identical roundoff. No new acceptance tolerance is introduced.

Image joins require unique native IDs, exact encoder/geometry order and grid equality, finite coordinates, pixel equality at the original 1e-12 absolute tolerance, full N by768 embeddings, frozen compartment/count-ID schema, unique valid cardinal edges and operator hash. The new BFS follows the frozen tumor-cardinal shortest-path definition with sorted boundary seeds. Undefined image depth is zero and anchor is false; no measured RNA changes the image pool. All native sites remain, including C1/H1. Four-neighbor construction belongs to the learner and is not performed here.

Required-support availability is verified separately when a truth source is decoded. C1's required invalid label leaves its primary report unavailable; H1's absent tumor-connective anchor leaves its primary report unavailable. Lawful valid native rows remain available for exact-F supervision. No query-dependent field is created.

A truth source may be decoded once per patient and reused across authorized purposes, but every return records purpose and exact F/recipient. A failed source remains poisoned within an instance. Source order of count rows and the immutable native output order receive separate SHA256 journal identities. ROW packets do not independently store native IDs; ROW order coverage is frozen source/encoder/geometry lineage, explicitly disclosed, not a fresh independent packet-ID proof. Historical H/h/T/r, counts or atom means are never used to invent native truth.

## Actual bounded checks and preserved negatives

Only these two test commands were issued. The first entry route failed before importing this source, creating a fixture or entering a callback:

```
python -m unittest tests.test_m1_aligned_relation_data_v1 -v
python -m unittest discover -s tests -p test_m1_aligned_relation_data_v1.py -v
```

The second command selected only this new file. It entered all six allocated IO mock callbacks once, with five PASS and one ERROR. The passing callbacks cover absent-release and exact roles/software/source schema; native order/H&E metadata/inference separation; whole-catalog two-stage arithmetic, low/missing library validity and reader cost; all8 exact-F/tuner/evaluator cache provenance; and independent order/catalog/key/duplicate-row reader failures with no retry.

Callback six first accepted complete ROW reuse, then intentionally changed A1's encoder SHA while all synthetic patients shared one file path. `payload_pins` correctly rejected inconsistent duplicate source identities while the test helper was constructing a card. The test expected a later reader error and did not catch this earlier contract rejection. Its intended payload-SHA mismatch/reader-failure counter predicate and trailing fixture-cap assertions were not reached. This is a preserved test expectation/fixture defect, not an observed scientific or reader failure. The executed source/test bytes remain untouched after the failed attempt. The author reported this fault to root, consumed no shared computational repair, and performed no replay. Root directs preservation of the negative and can allocate one independent-review callback to a correctly targeted adversary if essential; no repair or green-suite replay is released to this author.

Actual author callbacks6/6; learner fits0; linear oracles0; shared computational repairs0; RESOURCE invocations0; actual HER2ST RNA/encoder/geometry payload reads0; old scientific imports/calls0; downloads/installs/web/Git/core/old-card mutations0. Current libraries: Python3.12.5, NumPy2.4.6; installed Pandas2.3.3 and SciPy1.16.3 are not imported by this adapter. Requested model gpt-6.1-sol/ultra; independent runtime identity unavailable.

Ten distinct synthetic CSV/NPZ/JSON container files occupy8094B, below12 files/1MiB; they use N4 with shared generic payloads, not real data or a full-N resource experiment. Command logs remain versioned ignored records. The two command bodies were approximately0 and0.519 unittest seconds; actual second wrapper wall1.6574235s. No CPU/peak-memory efficiency claim is supported.

## Reader cost coverage and remaining dependencies

Every actual opened source is byte-hashed from its already-read bytes and records path, compressed/source bytes and purpose. NPZ costs record discovered keys, accessed array keys/dtype/shape/bytes/rows/columns. JSON costs record parsed key counts. CSV costs record decoded bytes, header feature count, source rows, parsed cells and every denominator cell actually summed. Source-lock file bytes are charged separately. Truth cache hits and each label-purpose request are explicit. This is physical reader-work instrumentation, not an estimate from N or a skipped denominator.

The passing target-cost mock verifies five opened files/6161 source bytes, one NPZ container/four arrays, three count rows/four catalog columns/twelve parsed and twelve denominator cells, with one source decode. These values describe its small synthetic files. Real RNA workload, row membership, catalog values, numeric joins, encoder container schema and native geometry remain unverified until a separately released NEW card read. The later single model resource fixture does not establish real reader cost; no full-N reader fixture or resource replay was performed here.

Full mandate and current PLAN4.77 were separately displayed untruncated before edits; entire AGENTS, operative STATE, D034/latest D141, entire working release and revision MD, and operative revision/input JSON were recovered. Bulk audited pin/role catalogs were parsed as metadata rather than claiming every repeated entry was visually displayed. Original `m1_her2st_data.py`, `m1_soft_reference_data.py` and `m1_tumor_distance.py` text were read; targeted guarded adapter/geometry/encoder/count/source-writer excerpts established frozen schema/arithmetic/order semantics. No original source was invoked.

Sources/test/report are frozen with pending writes0. Root integration, independent source review, possible test-expectation repair, ONE engineering resource/caps acceptance, exact private source/card freeze and explicit real release remain dependencies. No plan/menu/target/tolerance/scientific gate changes or new proposal were made. All prior negatives, closed allowances, one adaptive source, unknown independence/pretraining, ncal0, no confirmation/physical cost/full N3 and user final-mainline/material-scope boundaries remain.
