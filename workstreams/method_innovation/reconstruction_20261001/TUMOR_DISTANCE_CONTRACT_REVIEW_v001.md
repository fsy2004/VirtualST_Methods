# Prospective tumor-depth measurement contract review

2026-10-01, `/root/theory_readonly`, inherited gpt-6.1-sol / ultra, no fallback. **No blocking operator, leakage or working-variance error was found.** All eight H&E geometry/ID structures were rebuilt independently; seven report operators match exactly, and H1 remains unavailable. This source review does not release a measurement card or establish numeric headroom.

The reviewer did not originate this endpoint or author `m1_tumor_distance.py` or its measurement runner. Earlier REG evaluator authorship is disclosed but unrelated to the new endpoint. The review was performed before new RNA values; source/geometry verification is not independent biological validation. Only this NEW MD/JSON pair was written. No RNA numeric payload or compressed count file was opened; no count draw, fit, download, code/core/Git edit or card invocation occurred.

## Recovery and source depth

The entire USER_RESEARCH_PROMPT and entire PLAN4.52 were reread, then AGENTS, STATE D116 and relevant decisions, new operator/tests, complete geometry/measurement/reader source and prior endpoint-source record. Recovery hashes: mandate `4ead2d888bbf4a3841ffa52d923fc80a74ccaf8c22d5dc940f5ca65b4e983a69`; PLAN4.52 `20378d835a4a035d67d28ed0fd5764981b2a9c86896b2072bbe11ef8384548b0`; AGENTS `dec48765891ca6931ddfd1c168ac35ee8734c0383913f30093b4e4e626f46044`. Existing dirty root/agent work and prior cards/results were preserved.

Primary cached HER2ST XML SHA256 `0cb0892535b4f426c8622a3e8c7a2b8813351765ec8ca75ff15c5b8f56d14110` was verified. Sec3's annotation paragraph explicitly describes morphology-based pathologist annotation of the associated H&E. Its adjacent expression clusters are a separate product. Selected author README structure distinguishes ST-pat/lbl pathology labels from ST-cluster/lbl expression labels; the entire short ST-pat/lbl README says its labels came from annotated H&E. `m1_her2st_geometry.py` chooses ST-pat/lbl and joins these labels to integer native selection grids; it uses no RNA-derived clusters. This task reread those relevant contexts, not the full primary paper. DOI: `10.1038/s41467-021-26271-2`.

External H&E pathology labels are declared additional deployment inputs shared with every method. Their lawful provenance does not establish an automatic segmentation capability. Source code and metadata retain the prior G1/G2 naming discrepancy and documented adaptive overlap; no new identity or confirmation status is inferred.

## Independent reconstruction and fixed operator

For each of A1/B1/C1/D1/E1/F1/G2/H1, selection TSV and pathology TSV joins were independently rebuilt in selection order, with finite rounded label-grid matching and unique IDs. Cardinal edges were independently reconstructed from integer grid neighbors (+1,0)/(0,+1). All rebuilt spot IDs, grid positions, labels, edges and count-presence flags equal the hash-bound saved geometry metadata. H&E/selection/label/ID-cache identities and the eight geometry-JSON hashes were checked. No `load_geometry` call was used in this audit, because its legacy B1 ID reader opens a count stream.

Seven sections use ID-only JSON caches. B1 has no separate ID JSON; its count-row IDs/presence were taken from the already hash-bound `B1_geometry.json` metadata. Therefore B1 topology/operator and cached ID fingerprints are independently rebuilt, but its raw RNA row-ID freshness is not independently refreshed here. This preserves the no-count-file boundary. Root's future frozen reader separately verifies its raw count SHA before values.

An independent SciPy sparse unweighted shortest-path implementation on the full tumor-induced native graph reproduces the source deque BFS exactly. Seeds are invasive-tumor sites with cardinal connective-tissue neighbors. Non-tumor and unanchored tumor sites have depth -1. H&E dmax is the maximum anchored graph depth BEFORE measured count support; changing only count-ID presence leaves all depths/dmax unchanged.

Let u_i=d_i/dmax and S be anchored tumor sites present in frozen ID metadata. Require a measured seed, a measured positive-depth interior point and positive Sxx. Then `a_i=(u_i-mean_S(u))/Sxx` on S, zero elsewhere. Every available reconstructed operator has `sum(a)=0`, `a'u=1`, and exactly zero outside S. Artificial ignored RNA-key injection cannot change the operator. This is the ordinary least-squares slope with an intercept over fixed measured support, in units per whole-anchored-tumor relative depth. It is not a fitted graph model or calibrated physical distance.

| Section | Native | Tumor | Seeds | Anchored tumor | Fixed S | Undefined tumor | H&E dmax | Geometry |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| A1 | 348 | 284 | 17 | 284 | 282 | 0 | 13 | available |
| B1 | 295 | 63 | 10 | 63 | 63 | 0 | 8 | available |
| C1 | 177 | 128 | 9 | 128 | 127 | 0 | 12 | available |
| D1 | 309 | 140 | 27 | 140 | 139 | 0 | 7 | available |
| E1 | 587 | 340 | 4 | 61 | 61 | 279 | 9 | anchored support only |
| F1 | 691 | 577 | 55 | 577 | 577 | 0 | 17 | available |
| G2 | 467 | 140 | 38 | 140 | 140 | 0 | 8 | available |
| H1 | 613 | 90 | 0 | 0 | 0 | 90 | undefined | unavailable |

Missing anchored count IDs are 2/0/1/1 in A–D and zero in E–G. They do not shorten the tumor graph or redefine dmax. All 279 unanchored E1 tumor sites remain in the native audit with undefined depth/zero weight; E1's available report covers only61 anchored sites, not its whole tumor. H1 has no tumor-connective anchor and its whole primary query is unavailable (`operator=None`), rather than a scored zero. At most seven geometric patient reports exist before RNA validity. Numeric availability/headroom is still unknown.

The JSON companion binds each source identity, independently rebuilt ordered geometry fingerprint, count-ID fingerprint, measured-support-ID fingerprint, depth fingerprint and operator SHA. Available operator SHA256 hashes are A1 `b18413a7f3ae8c512607fa31fa73ab46994de6899cf30cc2e8c78d6e94ff0aac`; B1 `47db3a85288a0552bd396fdd5607cdd3f9c7ae5d3067ee0077975223c47d646f`; C1 `f92175bb206761543446a51acfba417b37a1d10bfdff7f9ef638b0df976088c3`; D1 `8ee93a11c45050e2b14dc465d6f18414c78084f01065075087f326d1c71db325`; E1 `4209dbc7f8243564f1815457535667a9139da2393478a3d4f7bb0695fc60bc9a`; F1 `776e20f1504e97d37c59388bcff79ef562a0f5777d9013f205d287d9175742da`; G2 `ba4f162405f4908c72d8046a0bebe57b1b962a209659eb49cdabcaa09a882105`.

## Exact prospective count measurement

Define C_i=C_CD3D,i+C_TRAC,i and L_i as the entire published section gene-catalog total. The two numerator entries are distinct denominator members. The future unlogged equal-marker mean CP10k is `z_i=5000*C_i/L_i`; then tau=`sum_S a_i z_i`. Do not log, reselect markers, drop marker zeros, smooth expression, or renormalize S after values. Different available-feature catalogs remain an assay/process limitation.

Under the stated working model C_i|L_i,pi_i~Binomial(L_i,pi_i), conditionally independent across sites, the unbiased site measurement-variance estimate is

`v_i=5000^2*C_i*(L_i-C_i)/(L_i^2*(L_i-1))`, and `v=sum_S a_i^2*v_i`.

The identity `E[C(L-C)]=L(L-1)pi(1-pi)` gives `E[v_i]=5000^2*pi(1-pi)/L`, the conditional variance of z. Thus tau²-v estimates squared latent slope under this working model. It omits cross-site covariance, capture/background/catalog bias and biological dispersion; two working SD is not a calibrated interval or clinical threshold.

Every needed S row, including any exactly zero coefficient, must have finite nonnegative integer catalog counts, 0<=C<=L, and L>1. Invalid/missing needed marker counts or denominator make the whole report unavailable; no post-value support deletion or centering. C=0 or C=L is a valid observation, although its plug-in variance is zero and is not a general certainty claim. Source reader enforces finite/nonnegative/integer catalog entries and marker/header/source identity. The two-marker variance helper inherits its integer/nonnegative guarantee from this validated reader.

## Measurement runner source review before card

`src/run_m1_tumor_gradient_measurement.py` was read in full. It requires a FROZEN_BEFORE_RNA FIT_ONLY_TUMOR_GRADIENT_MEASUREMENT card, exact A1/B1/C1/D1 order, CD3D/TRAC, SCALE5000, one invocation and zero models; verifies supplied source locks; creates an exclusive invocation journal; computes/checks operator SHA before calling read_truth; and checks the ENTIRE `measured_support` for valid z/v before the older `a!=0` report helper. The latter protects zero-coefficient sites from numeric support escape. Existing read_truth internally returns four historical marker channels/log-expression, but this runner consumes only first-two marker counts and catalog totals; it does not use the other outputs for selection or save them.

The future entry Boolean exactly requires at least2 available fitting reports, at least2 `abs(tau)>2sqrt(v)`, and patient-equal mean(tau²-v)>0 over available reports. All four requested reports remain in the journal. Failures preserve UNCERTAIN_COMPUTATION_NOT_MEASUREMENT; an exclusive journal blocks repeat invocation. Resource guards distinguish OS peak working set when available from boundary sampled RSS. Planned wall120s/CPU60s/2GiB are root-card fields, not resource measurements demonstrated by this review.

No routine source fix is requested. Actual final card must bind the reviewed sources, raw A–D count identities, geometry/operator hashes, missing-value policy, denominator/panel/scale, caps and one invocation before values. This review neither created nor executed that card. E–H numeric values/models remain closed; every prior endpoint/card/result remains frozen.

## Verification and scientific boundary

The existing three operator unit tests independently reran and passed with bytecode writes disabled: constant-null/unit-slope and unanchored retention, dmax before count support, and unavailable/invalid-edge cases. The independent all-eight rebuild additionally matched all seven available operator arrays exactly. These are computational/metadata findings, not measurement completion.

This is a new prospective relative CD3D/TRAC RNA localization slope from tumor–connective interface toward anchored tumor interior, under external H&E pathology. It has a biological interpretation as a restricted marker-RNA distribution, while cell counts, clinical immune exclusion, causal invasion and absolute physical depth remain unsupported. A–D headroom is fitting-only adaptation; a future seven-patient held-out pilot is adaptive one-source evidence and needs frozen roles/references. No2A remains a separate one-patient technical report, not an extra HER2ST reference patient. This contract replaces coordinate-only reports solely for a future estimand and cannot rescue old negatives or promote a final scientific mainline.

Source hashes at review: tumor operator `32b7ad392dc28b486e1c248ec5338c35e77b1e73fe5a2bc5c560820e6af551f5`; tests `6f5d6f5f2acc961fd900cae85e1546843f78735382522cfb7124b6235a5b4f03`; new runner `13a59dc3bbaf6818380372d7423d0c2b998043c4cfbf7e7dada6fb92d1e1071d`. The JSON records remaining helper/input hashes and all-eight fingerprints. Subsequent root changes require their own pre-card reconciliation.
