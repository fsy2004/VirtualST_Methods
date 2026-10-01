# Soft-reference learner computational implementation v001

2026-10-01; owner /root/virtualst_readonly. Status: **READY_FOR_INDEPENDENT_CODE_REVIEW**. This is an in-memory implementation of the existing TR revision2 design and agreed pre-science amendments. No scientific card, real model fitting, evaluation-RNA access or efficacy finding is released by this record.

## Scope and recovery

Writes are restricted to src/m1_soft_reference_learner.py, tests/test_m1_soft_reference_learner.py and this MD/JSON pair. The separately owned primitive and every previous design/contract/review file remain unchanged. HEAD was d92d0b034d52062ef316e0b0f8c47254d27edd3b; other owners' dirty files were preserved. No Git mutation, install, download or raw-data reader was used.

The entire active mandate (160 lines) and PLAN4.54 (96 lines) were recovered in bounded segments after truncated combined output, together with STATE's D118 entry, current decisions and live Git state. Entire original learner design and independent critic MD/JSON were read; JSON was completed through line681. The previously frozen design predates A-D results. Mandatory PLAN/critic exposure now includes the saved A-D aggregate: A below the fixed working margin, B/D above, C unavailable at one L=1 support row. No A-D raw RNA/count values or new E-H numeric outcomes were opened here. Original V2 proposer/V1 registration reviewer overlap is disclosed; this implementation and its checks are not scientifically independent hypothesis validation. gpt-6.1-sol/ultra was requested; separate runtime identity is unavailable.

## Stable interface and information boundary

ImagePatient(patient, embeddings[N,768], relative_depth[N], anchored_tumor[N], tumor[N], stroma[N], count_present[N], operator[N]|None) is image/registered-support metadata only. Undefined depth is NaN outside anchored tumor. FitTruth(patient, fraction[N], valid_native[N], operator[N]|None, primary_available) is a separate fitting object; invalid numeric targets remain NaN. Inputs are copied once and made read-only.

prepare_fold(images_F, truths_F) fits patient-equal six-PC mapping, fixed77 basis scaling and fitting response scale. It prepares patient-excluded R=F minus recipient banks and deployment F bank. F-only PCA/scaling may include supervised recipients: this is reference cross-fitting, not a strict all-nuisance cross-fitting theorem. Bank prototypes/capacities use H&E and registered count-ID support before value binding; reference fractions use patient-balanced valid native weights, never pooled sequencing depth. Raw F arrays remain in one shared preparation, not duplicated per fitted configuration.

fit_arm(prep, arm, tau, ridge) returns FittedArm with status, accepted, counters and compact diagnostics. predict_arm(model, image) accepts no truth, numeric validity or evaluation labels; recipients in F are rejected. It returns the full native fraction field or direct_fraction_report, named raw/unclipped/ROW/SOFT/HARD/constant-mean arrays and compact diagnostics. All native unknown/unmeasured slots remain. Root supplies fractions/roles and applies scale5000/evaluation; the learner has no filesystem or evaluator.

Stable names: SOFT_RESIDUAL, ROW_RESIDUAL, HARD_RESIDUAL, NU_BOUNDED_MEAN_DIAGNOSTIC, LEARNED_GLOBAL_BIAS, REFERENCE_CONTEXT, DIRECT_SEMANTIC_REPORT, Q_BOUNDED_MEAN_ABLATION, PLAIN_CONTEXT, ZERO. PLAIN_CONTEXT is the critic's PURE_CONTEXT. CONVERGED and NO_FIT are accepted; NUMERICAL_UNAVAILABLE and UNCERTAIN_OPTIMIZATION are retained failures. Root must keep every failed strong slot and block a positive comparison; no winner is selected here.

model_snapshot returns deployment-only mapping/basis scales, reference centers/b/r, fitting mean/sigma, coefficients/B, patient lineage and arm/tau/kappa/status. It excludes raw768 embeddings/native truths. Models share mapping/basis/bank and one deployment-packet cache from the preparation. Root owns snapshots, aliases, model caching, roles and aggregate caps.

## Objective and numerical contracts

Fixed K4 farthest-first/20-Lloyd H&E bank, cost ||phi-center||²/10, mu uniform over all native sites and nu=softmax(log b-mu'c) implement the frozen design. The independently frozen primitive supplies exact weighted ROW (kappa0), soft kappa1 and actual equality-column HARD; SOFT acceptance also requires a fresh convex gap. Pure fields are emitted separately.

The same pre-clipping native/report ridge objective is solved by Cholesky with relative normal-gradient residual<=1e-9; lambda in(.01,1), tau in(.5,2). The77 basis residual can leave the reference range; deployment clips to[0,1], and clipping/range diagnostics distinguish this from transport. REFERENCE_CONTEXT adds four attributed row columns (81); DIRECT uses the frozen90-dimensional semantic report basis and report-only objective, clipping the report to the legal slope range. PLAIN_CONTEXT has t=0, two actual lambda choices/four nominal tau aliases; ZERO makes no supervised fit.

Independent global bias never receives candidate q/Pi. Each objective evaluates exact residual ridge and analytic envelope gradient; bounds[-2,2], hard2000 optimizer evaluations, plus one separately counted final validation when an optimizer returns an iterate. Projected-gradient<=1e-6 is required; success flags alone are insufficient and no global nonconvex optimum is claimed. Hard-cap interruption has no returned final iterate and is retained as uncertain with zero final-validation calls.

Bounded nu-mean is an independent diagnostic, bounded q-mean a candidate-dependent ablation. Q shares actual SOFT work with explicit source/sweep attribution; attributed work is distinct from fresh solve counts. Since a'1=0, unbounded nu/q constant corrections are identity/null diagnostics for the gradient, not substantive opponents.

## Checks and authorized repairs

1. Initial unittest module invocation failed import because tests is not a package: zero tests executed, no code change. Corrected discovery invocation passed the original12 checks in0.577s (process2.5435s).
2. Repair1/2, agreed with root after critic: reference-bank failures are captured per bank instead of erasing otherwise-defined PLAIN_CONTEXT/ZERO; bank-dependent slots retain failure metadata. No K/support/role/objective fallback.
3. Repair2/2, requested by root before the fixture: models share lambda-independent deployment coupling packets; SOFT and Q share exact solved Pi/q. Cache key uses retained immutable ImagePatient identity plus source arm/tau, not patient ID alone, so a substituted same-ID image cannot reuse stale coupling.
4. Final discovery run passed15 checks in0.665s (process2.9687144s), exit0. The added checks demonstrate both repairs and a hard2001st-evaluation interruption. Remaining checks cover weighted ridge/report arithmetic, analytic bias finite differences, PCA/bank RNA blindness/order invariance, own-patient exclusion, deployment RNA mutation, full native support, context/ZERO identities, gradient constant-mean null, SOFT/HARD statuses, q attribution, snapshots, false-success bias/primitive failures and fixed-support validity.

Command: python -B -m unittest discover -s tests -p test_m1_soft_reference_learner.py -v, with OPENBLAS_NUM_THREADS/OMP_NUM_THREADS/MKL_NUM_THREADS=1. No pytest/install needed. The two authorized computational repairs are now exhausted; no substantive source/menu/cap change is made under this record.

## One resource fixture

Exactly one manually invoked deterministic dummy whole-pipeline fixture ran after green: four fitting patients ×12 native sites, one held image, all10 arms at tau2/lambda.01,9 supervised dummy fits+ZERO. Arrays are arithmetic fixtures without a biological teacher or scientific accuracy/effect calculation. All nine fitted statuses were CONVERGED and ZERO NO_FIT.

Internal wall0.4177777s, internal CPU0.015625s; full process/tool wall2.7472462s. Initial/final RSS77,746,176/79,712,256B; Windows OS peak working set79,773,696B; one thread. Caps were wall60/CPU30/RSS1GiB and not reached. OS peak includes process initialization; CPU has Windows timer granularity. No automatic repetition occurred.

Preparation used5 banks/100 Lloyd updates/1 PCA. Training fresh SOFT4 and HARD4, deployment1 each; Q fresh0 and explicitly attributes four training plus one deployment SOFT works. Global bias used3 optimizer+1 final validation,4 ridge solves. All arms together used12 training ridge solves. Fixture is a tiny computational resource observation, not assurance that a full real card converges or fits the proposed budget. numpy2.4.6/scipy1.16.3/psutil7.2.2.

## Root-owned dependencies and limits

Availability-only role amendment is outerA1 tunesB1, every other outer tunesA1; C1 valid native/reference rows remain despite primary unavailability. Root owns the prospective card and the common data-defined valid set/gate: no E-H outcome, tuner, marker, support or operator fallback. The critic's seven strong opponents and any failed-bias-slot uncertainty rule remain mandatory.310 globally cached unique supervised fits/344 task executions/360 nominal opportunities and120bank/240SOFT/240HARD ceilings are root accounting, not free capacity released by this toy. Deployment cache is necessary for those solve caps; all actual and attributed counters remain separate.

HER2ST is one adaptive source/eight author individuals; H1 geometric query unavailable, C1 numeric primary unavailable, pretraining overlap unknown. Count-denominator/catalog/probe, external H&E/pathologist labels, source support/rights and old negative-card closures remain as previously frozen. Private local source use does not settle per-file redistribution rights. No efficacy, confirmation, calibration or biological capacity identification follows from these checks. Independent source/evaluator review remains required before root freezes any new scientific card.

## Frozen source dependencies

Learner SHA256: ff60c969b81085ace314f91aa60217f73e517377ce4d9372495ed2c76c05a549.
Tests SHA256: a1900b821782f40a9e60916797edac59982c7c2bebf6f6ee6c99c237305aadaf.
Primitive SHA256: 68e12aba49fb29e360d369c6f9ee7fdb254e3cb46f42b609e286ea6252ecfab9 (unchanged).
Primitive tests SHA256: 6d0fac38edbcdcf188af989bc83b21c5d36e3aec71c7188cf689202d57c8ded1 (unchanged).
Critic MD SHA256:1aa42c8588b41600d0f03ace27226a9b73a44f68110663aeec3e3b284aeaaef4; JSON5d1c19265269d3b0a8233ae70373b23806a4b41c095cc166ca582f11ded33461.

The companion JSON records exact fixture counters, test/repair receipts and recovery hashes. All four owned files stop writes after final freeze pending independent review.

