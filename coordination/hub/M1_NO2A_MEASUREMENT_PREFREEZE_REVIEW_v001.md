# No2A measurement prefreeze static review

2026-10-01 Asia/Shanghai. Independent reviewer `/root/theory_transfer`, requested/accepted gpt-6.1-sol / ultra, no fallback. Full mandate and PLAN4.47 reread separately; STATE/D110 and live dirty ownership reconciled. Root owns source/protocol/card/core/Git. This reviewer read code and metadata, never imported the driver or pure API, opened any H5, executed a fixture, read actual RNA, or fitted a model.

**ACCEPT_BOUNDED_MEASUREMENT_PREFREEZE**, for the exact draft `work/research_20261001/root/no2a_card_draft_v001.json`, SHA9af1482c23acd44fb1c8585b143ae649a6b3a03f950859ae4b8a478c61ba9dec, and its15 source/input locks. This accepts computational/prospective coherence for one measurement-only invocation; it does not accept measured headroom, a binomial assay model, efficacy, calibrated risk or biological interpretation. A changed payload/source needs its corresponding prefreeze reconciliation.

## Scope and repaired findings

Complete files read: `src/run_m1_visium_measurement.py`, `src/m1_visium_reader.py`, `src/m1_visium_measurement.py`, both measurement/reader test files, `src/run_bounded_local.py`, `protocols/M1_VISIUM_NO2A_MEASUREMENT_v001.md`, the interface execution metadata and exact draft. The earlier geometry/acquisition contracts bind the source/header/support context.

The first driver text had two output-contract faults: an unavailable packet's `field=None` and `native_variance=None` became object-dtype NPZ arrays, and detailed invalid-site/reason index lists remained in tracked JSON. Both were reported before freeze. Root repaired the driver: unavailable measured vectors are now empty float arrays, with no padding; invalid indices and reason masks remain ignored/local; only aggregate invalid/reason counts enter the summary. Final repaired source was reread. The original text was observed in tool output; an independent old-source digest was not recorded. No frozen source or numerical outcome was changed.

Final source identities: driver b01f8dc1508c1c387c95e6204f6547f27f03450936f401dce68eeac573824722; reader f480564c7e0b86c868ade754c035e4ea2256ee3be79030f8ed9dded03597f574; pure API74d66ecdaa0ef68da148cbcf6dc48fec94266af92f9b45dbf6018a5c1e53ce0a. Full paths, bytes and all locks are in JSON.

## Data and support path

The driver uses the canonical NPZ keys `barcodes`, `geometry_fullres_xy`, `equal_site_mass` and `operators`. The exact bank retains2575 distinct source `in_tissue` barcodes and the two frozen geometry reports. Its lexicographic barcode order is explicit, not assumed to equal matrix columns.

The reader checks the fixed matrix shape17943x2575, native/source barcode set equality and uniqueness, unique stable gene identifiers and gene-expression feature types. It locates the two fixed Ensembl IDs, forms their combined count C from source CSC entries, and sums all entries of each filtered-catalog column for L. The full17943 targeted-probe catalogue supplies the denominator; no raw36945-catalog/whole-transcriptome abundance is inferred. Its lookup then reorders C,L by every frozen native barcode. No marker substitution, RNA-derived region, count-dependent support selection or subset-only denominator occurs.

The pure API makes the whole packet unavailable if any retained site has L<2, nonfinite/noninteger values, C outside[0,L], or counts outside the supported float64 exact-integer range. This includes sites unused by a query. It retains the full support count and supplies no measured field on unavailable packets; no invalid site is dropped, padded or rescued.

Before calling the count reader, the driver builds a depth4 hierarchy on frozen geometry/equal-site mass with zero placeholder feature values, maximum16 leaves. It sets each row of P to the spatial mean of its fixed leaf. The source ordering and geometry rule contain no C,L. This is a within-patient measurement projection, not a trained H&E predictor. AST ordering independently confirms `build_hierarchy` precedes `read_joined_counts`; no fitting call exists in the driver.

## Mathematical review

Let z_i=s C_i/L_i, s=5000, and assume the working law C_i|L_i,pi_i~Binomial(L_i,pi_i), conditionally independent across native sites. Then E[z_i]=s pi_i. The factorial-moment identity E[C_i(L_i-C_i)]=L_i(L_i-1)pi_i(1-pi_i) gives the implemented unbiased sampling-variance estimator

\[
v_i=s^2 C_i(L_i-C_i)/(L_i^2(L_i-1)).
\]

For fixed A, report covariance is A diag(v) A', with diagonal(A^2 v). Thus mean_q[(Az)_q^2-(A^2v)_q] estimates the corresponding squared true-report energy under this working law. For normalized spatial mass m, E[sum_i m_i(z_i-m'z)^2] equals true spatial heterogeneity plus sum_i m_i(1-m_i)Var(z_i). The implemented subtraction is correct and remains unclipped, including negative estimates.

For fixed P, projected report covariance is AP diag(v) P'A'. The code first forms AP and then its squared-row variance; it does not incorrectly treat averaged sites as independent. With R=A(P-I), the reported corrected squared discrepancy `(Rz)^2-R^2v` estimates `(R s pi)^2`. This is a fixed-projection report approximation diagnostic; it is not a predictor test or a biological bias estimate.

The entry gate requires both absolute observed reports strictly above2 estimated sampling SD and corrected ZERO energy>0. This is exactly the prospective working measurement screen; it is not a simultaneous confidence interval, significance test, patient-risk calibration or a model winner. At boundary counts an observed v may equal zero. Marginal unbiasedness in repeated working-law draws does not give conditional coverage for this observed packet. The heterogeneity and projection values are descriptive, outside the linear entry gate; negative corrections are preserved.

## Card, persistence and resources

The exact draft permits one invocation, zero retries, zero models, one No.2A source patient and no other patient outcomes; scale5000/depth4 match the static source and protocol. Caps are120s wall,60s CPU,1GiB sampled process RSS,8MiB ignored arrays and128KiB tracked aggregate output. The draft locks actual small input files and sources, not the1.323GB archive; its `read_bytes` hashing does not allocate that archive. Fourteen non-H5 locks were freshly independently rehashed. The sole filtered-H5 lock was compared with the acquisition SHA and current24457302-byte file length only, preserving the no-H5-read boundary. The driver will freshly check that actual input hash before any interpreted count read.

The exclusive `invocation.json` and exclusive summary paths block reuse. The count data and site vectors, including invalid indices, are saved only in the ignored NPZ; tracked summary contains aggregate/report values and counts. The ignored-output size check is in the driver. The128KiB aggregate check is a root final-output obligation, acknowledged before freeze; it is not an internal driver size guard. If a computational stop follows any possible RNA read, its exposure/attempt history must be retained rather than called unread or retried under a renamed card.

The external wrapper samples child CPU/RSS every.05s, enforces the caps, and reports startup-inclusive wall. Internal final elapsed/CPU checks complement it. Both explicitly leave continuous peak unverified; this review does not certify actual memory/time use. Any future wrapper termination or final guard failure is computationally NOT_EVALUATED.

## Evidence limits and remaining obligations

The six pure artificial tests and their one execution are recorded in the interface metadata: complete12-outcome binomial enumeration, projected covariance identity, invalid-support behavior, unclipped corrections, strict-margin gate and structural errors; no real files/optimizer. The separate constructed3-gene/4-site H5 fixture checks full-column sums, stable marker rows and permuted/nonmatching/duplicate barcode behavior, with root-reported one passing test. This reviewer read the fixture source and retained the parent-reported outcome without replay. These checks are computational evidence, not actual assay headroom.

The generic reader does not exhaustively validate feature-array lengths or integer dtypes for CSC indices/pointers. The actual source's immutable hash and upstream audited header/dtypes bound this particular contract; this is not a general certified H5 importer. The pure API cannot prove A/P provenance or projector properties; the external geometry bank and driver supply that contract here.

Conditional binomial independence, source tissue selection's independence from RNA, assay/probe capture, cross-site covariance and biological variability remain unverified. Geometry is technical localization, with no semantic connective/invasive classes, calibrated mpp or quantified registration error. One patient and2575 sites supply neither generalization nor calibration; ncal0/qInfinity and all closed negative experiments remain unchanged. Root alone freezes and executes the accepted exact payload and later checks actual join, saved arithmetic, no model call, resource/size caps and the bounded resulting decision. There are no remaining blocking static findings for this exact card.
