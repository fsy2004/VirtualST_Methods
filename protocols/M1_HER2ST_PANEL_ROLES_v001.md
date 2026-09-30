# M1 HER2ST measured marker and source-role contract v001

2026-09-30 Asia/Shanghai. Source/panel construction under D085/D100-D103 and PLAN4.41. Requested/accepted model: gpt-6.1-sol / ultra; separate runtime identity is not exposed. This contract is ready for integration into the root's prospective card. It neither assigns new folds nor releases expression parsing, fitting or outcome inspection. Geometry and algorithm contracts are separately owned.

## Source individuals, aliases and prior use

The [original HER2ST article](https://www.nature.com/articles/s41467-021-26271-2), Results opening and Sample acquisition, identifies eight individuals A-H and within-tumor replicate sections. Its [deposited dataset](https://zenodo.org/records/4751624) describes patient/section filenames. The immutable author tree binds 36 sections: A-D have six each; E-H have three each. These are source-reported individual groups, not 36 independent patients. Exact tissue-block identifiers and the mapping of section suffixes to physical pieces were not established; C1/D2/E1 are retained as source section/replicate labels, not promoted to block IDs. IHC/subtyping used a different tumor piece according to the primary Methods.

| HER2ST group | Source filename identifier | All sections at author pin | Canonical isolation key | Known alias/use |
|---|---|---|---|---|
| A | 9769 | A1-A6 | HER2ST_2021_A | HEST SPA154-SPA149, source metadata aliases |
| B | BT10737 | B1-B6 | HER2ST_2021_B | HEST SPA148-SPA143; B1 structural development intake B03 G0 |
| C | 5714 | C1-C6 | HER2ST_2021_C | HEST SPA142-SPA137, source metadata aliases |
| D | 10426 | D1-D6 | HER2ST_2021_D | HEST SPA136-SPA131, source metadata aliases |
| E | BT23567 | E1-E3 | STNET_HER2ST_BC23567 | ST-Net BC23567 D2/E1/E2; HEST HER2 SPA130-SPA128 and ST-Net SPA104-SPA102 |
| F | BT23810 | F1-F3 | STNET_HER2ST_BC23810 | ST-Net BC23810 D2/E1/E2; HEST HER2 SPA127-SPA125 and ST-Net SPA101-SPA99 |
| G | BT23903 | G1-G3 | STNET_HER2ST_BC23903 | ST-Net BC23903 C1/C2/D1; HEST HER2 SPA124-SPA122 and ST-Net SPA98-SPA96 |
| H | BT24044 | H1-H3 | STNET_HER2ST_BC24044 | ST-Net BC24044 D2/E1/E2; HEST HER2 SPA121-SPA119 and ST-Net SPA95-SPA93 |

All twelve E/F/G/H author image objects have exactly the bytes and Git-blob identities of corresponding local ST-Net images. G1/G2/G3's C1a/C2a/D1a names map to the identical C1/C2/D1 image objects. In particular, G2 is confirmed overlapping source material with BC23903_C2; it remains G2 in HER2ST and is not renamed to G1. The [ST-Net primary dataset](https://data.mendeley.com/datasets/29ntw7sh4r/5) explicitly routes patient/replicate associations through metadata.csv. Its existing 7,857-byte primary cache passes the registered SHA-256; current direct retrieval returned HTTP403. HEST aliases use already-viewed source metadata, with file hashes bound in the manifest; no HEST raw files or models were fetched. Metadata lineage and exact image equality establish grouping obligations, not identical raw sequencing measurements.

E1/F1/G2/H1 count files are not compressed, uncompressed, or newline-normalized byte-identical to their ST-Net matrices. Every HER2ST spot ID is contained in its matched ST-Net raw ID set. HER2ST headers use symbols; ST-Net raw headers use Ensembl IDs, so literal header intersections are empty. No numeric count token or identifier-to-symbol outcome mapping was used to infer RNA equivalence. Treat the source specimens as reused irrespective of processing differences.

The exact frozen R0 roles are:

| Source patient / HER2ST alias | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|
| BC23567 / E | mean_fit | mean_fit | mean_fit | evaluation | mean_fit |
| BC23810 / F | mean_fit | mean_fit | mean_fit | mean_fit | evaluation |
| BC23903 / G | evaluation | mean_fit | mean_fit | mean_fit | mean_fit |
| BC24044 / H | residual | evaluation | residual | residual | residual |

Each role extraction matches the historical fold JSON hash in R0's completed run receipt. Tuning patients entered final mean-predictor refits; fold pipelines/panels differed. These out-of-fold uses do not form one independent calibration set. R0/R0A and subsequent changes make their comparison history adaptive development. C15/C16/C17 input manifests retain BC24044 as residual/fitting and BC23903 as evaluation; E/F do not occur in that restricted nine-patient packet, although the earlier R0 pipelines used them. Registered input presence is distinguished from actual efficacy execution: C15-R2, C16-R4 and C17-R4 completed comparisons; earlier computational stops remain stops. No old run is reopened here.

B1/BT10737 was already opened for the September 18 B03 G0 structural contract, including count-integrity statistics, with zero model runs. Its September 29 label/header audit and current encoder pilot are additional design/resource exposure. No BT10737/BC10737 entry, or the A/C/D filename identifiers, occurs in the bounded 23-patient ST-Net source metadata. This establishes absence from that source table only. Other rehosts, undisclosed tissue pieces and encoder pretraining overlap remain unknown; unknown does not mean clean.

Before any new role allocation, all patient aliases, sections, serial pieces, HEST rehosts and derived caches in a row above must share one isolation key. Unknown additional matches are conservatively quarantined together until resolved. A future finite card may assign whole keys to fitting/inner tuning/outer development roles, refitting every learned nuisance within the corresponding fitting boundary. All eight current keys are designated adaptive-development material for this construction; there is no new independent confirmation or calibration group and no new split is executed by this document.

## Fixed external marker membership and measured availability

Freeze the complete intended marker catalog, in order, as **CD3D, CD3E, TRAC, CD8A**. These slots remain in the availability ledger even when an outcome is unavailable. [HPA CD3D](https://www.proteinatlas.org/ENSG00000167286-CD3D/single%2Bcell) and [HPA TRAC](https://www.proteinatlas.org/ENSG00000277734-TRAC/single%2Bcell) classify their RNA as T-cell enriched. [CD3E](https://www.proteinatlas.org/ENSG00000198851-CD3E/single%2Bcell) is a T-cell receptor complex marker whose atlas profile includes additional lymphoid groups. [CD8A](https://www.proteinatlas.org/ENSG00000153563-CD8A/single%2Bcell) has an NK/T-related profile. TRAC identifies the alpha constant chain; the score does not exhaust all T-cell lineages. These external semantics support a marker-localization readout, not a cell-state or cell-count estimator. Exact accessed snapshots and hashes are in the manifest.

| Outcome object | Fixed membership / weights | Truth availability |
|---|---|---|
| Primary common measured core, TCORE2 | CD3D, TRAC; 1/2 each | Both exact headers present in A1/B1/C1/D1/E1/F1/G2/H1 |
| Intended extended TCR core, TCORE3 | CD3D, CD3E, TRAC; 1/3 each | Unavailable in A1 because CD3E is absent; available-header status in other seven |
| Separate CD8-associated RNA channel | CD8A; weight 1 | Header present in all eight; no specific CD8-T count or activation claim |
| Intended four-marker audit catalog | CD3D, CD3E, TRAC, CD8A | A1's CD3E slot is unavailable; full catalog remains recorded |

The primary two-marker object is selected prospectively from external lineage semantics and exact assay coverage before any expression-value or predictive-outcome analysis. It is a deliberately restricted, identically defined report across eight source groups. It does not claim to recover the unavailable three-marker object. No patient-specific weight renormalization, favorable test gene deletion, substituted gene, measured-zero replacement, detectable-expression filtering, PCA/loading learning, or test-PCC selection is allowed. Header presence is availability, not evidence of detection or T-cell abundance. CD8A is neither mixed into the primary score nor used to rescue a negative primary result. The intended catalog and unavailable fractions remain visible in all results.

For the first minimal common-field comparison, the executable primary molecular field has exactly the two TCORE2 channels. Any separately declared wider-panel fit must preserve a distinct missing-mask contract and cannot be called the same complete four-gene field. Every arm receives identical targets and availability rules. Fitting-role target standardization may aid optimization, but predictions must be returned to the fixed unscaled log units before the equal-weight score; learned SDs cannot silently change biological weights.

## Measurement transform and regional truth

For source section s, site i and every gene g in its published count header, define its available-feature library total L_si = sum_g c_sig. Once a separate card permits numeric parsing, validate nonnegative finite integer counts and positive L before forming any outcome. A nonpositive/invalid/missing library is unavailable, never zero. Define

    y_sig = log1p(10000 * c_sig / L_si),
    TCORE2_si = (y_si,CD3D + y_si,TRAC) / 2,
    d_sq = A_sq TCORE2_s,

where the separate geometry contract orients A as stroma minus invasive-tumor induced native-support marginals. Positive d means a higher measured relative marker score in that paired stromal support; the opposite direction is equally admissible. The sign is not a predicted prior biological truth.

**Order is fixed:** total all published measured features -> CP10k per gene -> log1p per site/gene -> equal marker average -> weighted regional contrast. Neither log of regional mean counts nor log of the combined marker sum is this target. The all-feature denominator avoids normalizing away the marker program by its own sum. The factor 10,000 defines conventional operational units, not a biological threshold. Different source header sizes show that L is the available published-feature total, not a verified complete transcriptome/captured-molecule total. Its dependence on cell mixtures, upstream processing and library composition limits absolute biological interpretation. This is a new fixed observation convention, not a reproduction of the original article's SCTransform/deconvolution workflow. No RNA smoothing, source-outcome batch correction or RNA-derived region/compartment is introduced.

Target-patient L and RNA construct evaluation truth only. They are not image features, inference inputs, region masks, context, reference adaptation, or deployment-side normalization. Inference predicts the frozen transformed channels from H&E/support/fitted objects. All training-derived objects, including feature and target scales, are learned inside the declared fitting roles and shared fairly by arms.

All source sites and unavailable rows remain in the audit. A1 lacks count rows for 17x14 and 18x20; C1 for 18x20; D1 for 11x17, 17x14 and 18x20. The geometry card may prospectively define its measured native support from ID/header availability before values, retaining these six locations as unmeasured. A query with positive weight on a missing outcome is unavailable as defined; it is not renormalized after outcomes or zero-filled. F1's one and G2's eight nonfinite author-label rows likewise remain unresolved in the source ledger and require the geometry owner's explicit rule. No outcome-driven patient exclusion is permitted.

## Direction, magnitude and operational tolerance

No externally validated clinical or biologically meaningful numeric threshold for this exact mixed-spot CP10k/log1p CD3D/TRAC boundary contrast was established in this bounded source check. The [original TIL Working Group recommendations](https://tilsinbreastcancer.org/wp-content/uploads/2017/11/Salgado-et-al.-Annals-of-Oncology-2015.pdf), Table 2 / PDF page 6, define a histological stromal-area percentage. Their historical cutoff discussion cannot be converted into this RNA-score margin. This document does not claim that no later TIL clinical thresholds exist. It establishes that the inspected sources supply no calibration from those other assays/definitions to this score. Primary HER2ST CD3 IHC supports a lineage marker context but is not a matched spot-wise clinical threshold validation.

Consequently, continuous patient-equal contrast error is the primary estimand. A descriptive direction/magnitude report uses an **operational tolerance**, with no clinical meaningful-effect language. The root's [M1A prospective card](M1A_REAL_COMPARISON_v001.md) specifies the following fitting-only sensitivity rule, without using evaluated patients:

1. On each outer fitting pool only, create 64 fixed complementary binomial half-depth allocations at seed 20260930 for the available primary reports. Normalize each half over all available measured genes with the same CP10k/log1p order. Reuse the fixed H&E/ID-defined query bank; do not create favorable regions from counts. Zero-library halves or missing truth remain unavailable. Exact aggregated noncore count remainder may replace separate gene-wise draws for the total, preserving the declared conditional distribution.
2. Within each fitting group, obtain the 95th percentile of its absolute half-to-half primary-contrast discrepancies; tau_fit is the median of these group-specific tolerances. The squared sampling reference is the equal-group mean squared discrepancy. Quantile/tie semantics must be fixed in code/card and missing denominators retained. Freeze tau_fit and the entire fitted pipeline before outer development prediction/scoring. The grouped-development loader may decode registered RNA caches in advance, but no evaluation-group RNA may enter that fold's fitting/selection/tolerance objects; do not describe cached RNA as unopened confirmation.
3. Apply the fixed multipliers 1 and 2 with neither selected by evaluation. These values are in the fixed unscaled score units. If fitting truth/allocations cannot support the rule, report continuous error and sign as exploratory; do not fabricate a tolerance.
4. For an arm's predicted contrast, emit a positive or negative measured-localization claim only if the prediction exceeds the positive tolerance or falls below its negative; otherwise abstain. For descriptive scoring, the corresponding complete measured truth must cross the same bound in the same direction and amplitude error must be no greater than that tolerance. Any emitted claim failing a condition is wrong. Retain absolute magnitude error, wrong/abstained/unavailable counts and fixed requested denominators, with equal outer patient weighting.

This is a new fitting-only sensitivity construction, not a rerun of the closed D054 experiment, an independent recapture, original-depth assay-noise estimate, confidence bound, biological margin, or calibrated release. Complementary halves are conditionally dependent and operate at lower depth. They provide an operational stability scale only. Serial sections at nonidentical supports are also not technical recaptures. No tau is computed by this worker. The root card binds allowed numerical cost and adoption before outcomes. Its operational effect screen cannot be equated with clinical efficacy by naming this tolerance meaningful.

## Rights, readiness and remaining limits

Zenodo's current record metadata declares CC BY 4.0 for the deposited HER2ST processed-data resource; ST-Net's primary landing also declares CC BY 4.0. The pinned HER2ST GitHub tree has no file-specific license, and identity with encrypted Zenodo archive members was not verified. Do not infer unconditional redistribution/training rights for every GitHub artifact from the article's own license. Continue the authorized private local study with provenance/attribution, preserve the per-file ambiguity, and do not redistribute raw files or accept new access terms. Controlled EGA sequencing was not accessed. HPA pages supply external membership semantics only; their expression tables are not training data in this contract. No public release or external contact is authorized here.

**Ready:** eight canonical source isolation groups and their alias/history ledger; fixed measured two-marker primary target; retained full intended catalog; exact missing truth and transform rules; a fitting-only operational tolerance proposal. **Remaining:** tissue-block detail, additional/unverifiable encoder-source overlap, raw count equivalence across rehosts, precise GitHub per-file rights, and separately owned registration/support/geometry/resource/card checks. These limits permit honestly labeled patient-grouped adaptive development once the root completes its finite card; they do not permit independent confirmation, activation/state/immune-exclusion diagnosis, cell abundance, calibrated patient safety or assay savings.

The authoritative machine-readable receipt is [m1_her2st_panel_roles_v001.json](../manifests/m1_her2st_panel_roles_v001.json); the compact evidence report is [M1_PANEL_SOURCE_20260930_v001.md](../workstreams/method_innovation/M1_PANEL_SOURCE_20260930_v001.md). Raw downloaded sources and source-only scripts remain ignored under work/m1_panel/. Every source access outcome, date, byte count and available hash is preserved there and in the manifest. No core/Git, geometry, algorithm, old raw data or old scientific output was modified.
