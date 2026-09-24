# B04: theory transfer and candidate method paradigms for N1 and N3

> Historical English reconstruction of the 2026-09-19 B04/D016 output. It adds no experiment and leaves the old A1–A3 implementations frozen.

The user selected N1 and N3 for Stage 3 and an entry into separate Stage 4 minimal specifications. Neither algorithm efficacy, prevalence of the proposed defect, nor originality was established. No third independent route was added. A2 remained a conditional reserve, and N2 a measurement-assumption check.

| Route | Estimand | Method opportunity to falsify | Already-known ingredient that alone is not innovation |
|---|---|---|---|
| N1 | Local expression differences and ordering in new patients at the same measurement scale; point levels assessed separately. | Use deployment-observable image context on common morphological support to constrain transferable local relations, detecting errors invisible to patient-mean constraints. | All-pair equal-weight squared differences, centering, whole-slide context, or source-domain adversarial learning alone. |
| N3 | Directional regional/program comparisons in a new patient, with report risk, retained content, and resolution explicit. | Calibrate the complete patient spatial report and study constrained region merging and rejection at fixed information and resolution. | Ordinary conformal prediction, patient splitting, threshold rejection, or a generic invocation of nonmonotone risk control. |
| A2 reserve | Predictive gain beyond a measured composition proxy, with a true-state reading requiring more evidence. | If an independent auditable composition/state reference becomes available, examine proxy-error effects. | Predictable RNA residual, cross-fitting, or excluding target genes alone cannot identify true state. |

Detailed transfers are in [N1](../literature/theory_n1_b04.md), [N3](../literature/theory_n3_b04.md), and [alternatives](../literature/alternatives_b04.md). Shared contracts and strong baselines could save cost, but the routes were not to be joined merely for architecture; evidence and the user would decide whether one final problem emerged.

## Direct competition and corrections

HistoGPA already had context gating, SEAL source-domain adversarial training and expression-supervised representation, and CPNN's spot branch a PCC objective. Thus "remove patient background," "add context," or "learn relative relationships" needed a concrete comparison, not an immediate method claim. Sources: [HistoGPA](https://arxiv.org/html/2607.24364v1), [SEAL](https://arxiv.org/html/2602.14177v1), [CPNN §3.2](https://arxiv.org/html/2603.18461v1#S3.SS2).

D017 corrected a prior CPNN summary: cell2location consistency was in the bulk branch; the spot branch substituted PCC and retained prototype regularization. PCC axis and per-fold reference isolation remained unknown. Missing reporting was not evidence of leakage, and the bulk supervision budget could not be assigned to the spot branch. Historical B03 entries were retained.

The ISBI 2026 accepted text included target-cohort calibration labels for its CPTAC study. STImage listed 4,422 and 4,421 patch pairs but did not describe patient independence. These were not no-target-RNA-calibration shift guarantees. [Accepted text §§2–3](https://discovery.ucl.ac.uk/id/eprint/10227128/1/ISBI%20(1).pdf).

A 2026 stability-based nonmonotone CRC and informative-selection SCIP already existed. The former's theorem requires exchangeability, a symmetric algorithm, and a valid stability margin; §2.4 left bootstrap-estimate validity for later work. Substituting a small-patient bootstrap estimate does not create a finite-sample proof. SCIP also has sampling and permutation-invariance conditions; correlated spots cannot be imported as independent examples. See [nonmonotone CRC](https://arxiv.org/html/2602.20151v1) and [SCIP](https://arxiv.org/html/2605.27012v1).

## N1: from direct transfer to falsifiable modification

Let Z be local image representation, C permitted H&E neighborhood or whole-slide context, and Y measured expression under fixed assay and processing. Prespecified within-section pairs come from image and physical location; d=Y_i−Y_j. Evaluate f(Z,C) point values separately from f_i−f_j. Do not use target-patient RNA mean to restore level. If program weights are learned, fit them only inside training.

Retain a sequence of direct controls at one representation: patient-equal ridge, within and within-between, simple context interaction, patient-anchor, and appropriately regularized patient-DRO. Add strong HistoGPA/CPNN/SEAL where code and information budgets allow. Extra pairs do not increase independent patients. Stop a new mechanism if a strong representation or simple context fixes the target failure.

One proposed modification, not then a discovered algorithm, was a conditional moment of local-difference residuals on predeclared common morphology support and context:
m_pb=weighted_mean[ψ(Z_i,Z_j){d_ij−(f_i−f_j)} | patient p, condition b].
The proposal was to ask whether this residual–morphology association consistently shifts across patients and whether constraining it inside shared support repairs local relations. Freeze ψ, group b, weights, and allowed context before development-test results; fit learned parts within inner training; do not force low-overlap groups together. It might reduce to known conditional moments or robust learning and lacked an originality audit and derivation then.

The predicted distinguishing case was near-zero mean residual but erroneous patient-specific local slope: a conditional relation diagnostic could see repairable error missed by mean anchor if observed C genuinely carried transfer information. A patient×image interaction breaks the exogeneity condition of the original anchor theorem, which cannot be cited as protection for this new target. Stop if constraint removes true C-explained heterogeneity or gains arise from centering, capacity, smoothing, or added labels.

The decisive order: use identity-audited multi-patient, multi-section development data and match training amount for another section of the test patient visible versus a wholly held-out patient; report point level, within-section difference/order, and regional localization. A deployment gap is not causal proof of a background shortcut. Only residual local errors under strong baselines motivate the conditional mechanism; level-only gain narrows the question. One-first-section-per-patient G1 could not perform this diagnosis and was not automatically resumed.

## N3: patient-level spatial reporting

Freeze image-defined regions and gene/program weights. A supported regional contrast Δ(A,B) is an area-weighted measured-expression difference at matched scale. Report positive, negative, or insufficient evidence according to a prespecified minimum-effect tolerance. The reference is measured ST, not error-free state. Expression-interval coverage, report conditional error, across-patient expected FDP, and FCR are distinct.

The Stage 4 working rule, with τ≥0 still unfrozen, was: positive claims Δ>τ, negative claims Δ<−τ. A positive claim with Δ≤τ and a negative claim with Δ≥−τ are wrong, even if their sign is correct. Patient FDP is number of wrong claims divided by max(1, reported claims); an empty report has FDP 0 and utility 0. τ, program family, claim unit, and measurement scale had no chosen real values and were not frozen endpoints.

A native baseline freezes predictor and a finite report-strategy family, computes a bounded loss for each complete patient, and applies LTT. Also retain fixed regions with simple score rejection, within-group absolute-residual intervals, and native SCIP/HCP only if assumptions apply. Separate model training, strategy selection, calibration, and development testing by source patient. Repeated rebuilding from calibration results invalidates a fixed-strategy argument.

The proposed N3-M1 was a finite spatial reporting layer: H&E-defined nested regions, nonduplicated candidate reports, and a choice among fine report, one interpretable coarser level, or rejection within preregistered maximum physical diameter, rare-region preservation, and scale range. A task-specific report construction would need to preserve more usable spatial content at matched risk, information, and parameter search; simply wrapping LTT would not suffice.

Selected hierarchy nodes must make a nonoverlapping full or partial partition at each output scale; a parent and child cannot both be counted. Freeze allowed region comparisons separately. Shared reference B may appear in several distinct comparisons; union-area utility counts its spatial support once, not once per claim. Match or stratify physical support; identical maximum diameter alone is not equal resolution.

Merging changes target and truth, so retain each report's support and scale. Compare area, number of regions, physical resolution, and prespecified rare-group retention separately, without hiding cost in a weighted score. A fixed-region LTT, direct SCIP, or simple rejection reaching the same risk/resolution/utility defeats the need for a complex report layer. Compare coarsening with a baseline coarse from the outset, evaluate each fixed scale, and never propagate a correct parent result into all its children. Cross-scale summaries are risk–utility–resolution tradeoffs, not improvement on one unchanged fine estimand.

N3-M2 was only a conditional alternative: if an evidence-based shift range could be defined, report risk sensitivity over it, separating weight assumptions from changed conditional relationships. Stop when the range lacks provenance, depends on target RNA, or yields near-total rejection. Conceptual overlap with A3 did not restart its old LP or create arbitrary-shift coverage.

## Checked algebra and constructed boundaries

These are known identities or explicit examples, not real-patient experiments or new theorems.

1. The all-pair residual identity is Σ_{i<j}(r_i−r_j)²=nΣ_i(r_i−rbar)². A separable pair regression is centered MSE; [PADRE Eq. 12–20](https://wenhao-gao.github.io/assets/publications/2021_PADRE_JCIM/paper.pdf) discussed it. Not every nonseparable model follows this equivalence.
2. If each patient has balanced X=±1 and Y=β_pX, mean residual is zero at any shared slope b, so a patient one-hot mean anchor misses slope heterogeneity. In a separate two-world construction, training has fixed S=+1 while target Y=2±X under identical visible H&E and training data. No H&E-only algorithm can know both correct rankings; image density ratio is 1 and cannot detect the conditional change.
3. Ordinary split/HCP construction places mass 1/(K+1) at ∞. At K=8 a 95% quantile is ∞; for α=.05, at least K=19 is necessary for a finite quantile in that construction. This is not a universal minimum for reliability methods. HCP also requires hierarchical exchangeability and a specific new-group point-sampling estimand; it does not cover arbitrary ROI. [HCP Eq. 6/Theorem 1](https://arxiv.org/html/2306.06342).
4. FDP need not decrease with a stricter rejection threshold; 90% overall coverage may concentrate every error in a 10% rare region. Distribution-free conditional coverage has an impossibility boundary under stated conditions, not a blanket impossibility for all structured models. [Coverage limit](https://www.stat.berkeley.edu/~ryantibs/papers/limits.pdf).
5. In the special design of independent-patient Bernoulli "at least one false report," fixed strategy, and eight zero failures, the one-sided 95% exact upper bound is about .312. At least 29 zero-failure patients make that bound ≤.1. This is not expected-FDP control or a universal sample-size rule; eight development patients are not eight independent calibration patients.

The A2 proxy-residual and N2 noise-ceiling counterexamples appear in the alternatives report. They identify information boundaries, not proof of method invalidity or novelty.

## Stage 4 gate and evidence boundary

The next batch was to specify minimal data/inference APIs and registered configurations for these paradigms, starting with native and cheap controls. Shared fields: source_patient, section, assay, physical_support, image_context, RNA_fit_boundary, gene_or_program_rule, split_role, and pretraining_overlap. Unknowns cannot become slide IDs or defaults.

Missing prerequisites included legal paths and sizes for strong representations and code, multi-section patient mapping, original and reprocessed image scale and registration, and N3's independently holdable patient count and report unit. Check local files and metadata first; do not start G1, a full tuning sweep, or a large download. If data only support diagnosis, do not claim low FDR or 95% coverage. Spots cannot substitute for missing patients.

Writing a new loss was not enough for Stage 4: it needed a behavior difference from direct transfer, a falsifying result, and a deployment-input contract. Otherwise retain the simple baseline and return to the defect. A real pilot would separately register hypothesis, data, time/storage/fit limits, and stopping. No real model trained, no new raw data downloaded, and no final confirmation cohort chosen in B04.

B04 was a bounded N1/N3 theoretical search, not a restarted full-field review or literature freeze. Per-operation logs search_b04_*.jsonl and manifests/b04_audit.json contain counts, hashes, and access failures. Reading depth remained per observation; author performance was not independently reproduced. Nature Methods checks continued from the official pages read on 2026-09-18, covering important use, substantive difference, strong comparators, applicability, and reproducibility. Direct access to official aims failed, though a search index was visible; do not say all requirements were refreshed. This batch created falsifiable paradigms only, without a journal-grade verdict. The [assumption ledger](../protocols/assumption_ledger.md) links assumptions to consequences and checks. D016 and PLAN/STATE held the user's choice; full original mandate rereading was required after compaction.