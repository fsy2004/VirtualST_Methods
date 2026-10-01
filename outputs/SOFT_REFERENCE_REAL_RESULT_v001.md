# Soft-reference real development result v001

2026-10-01. **STOP_ABSORBED_ADAPTIVE, independently audited.** One prospective card completed once, with 310 unique supervised fits and no retry. The candidate does not demonstrate benefit over all required strong controls on this already adaptive HER2ST source. The original N3 research goal remains active; this tested learner is closed.

## Actual comparison

The same fixed CD3D+TRAC fraction gradient, scale5000, native tumor-depth operator and patient roles apply to all methods. V=A1/B1/D1/E1/F1/G2. C1's required library L=1 and H1's absent tumor/stroma anchor remain unavailable; valid native rows from both may supervise other patients. No patient is removed because of sign, low signal or poor prediction.

| Method | Patient-equal MSE | Candidate strict wins | Candidate's prespecified criterion |
|---|---:|---:|---|
| SOFT_RESIDUAL candidate | .309542336829 | — | All seven rival criteria required |
| ROW_RESIDUAL | .230062252933 | 4/6 | Fail: higher mean loss |
| LEARNED_GLOBAL_BIAS | .230160646077 | 4/6 | Fail: higher mean loss |
| REFERENCE_CONTEXT | .230062262919 | 4/6 | Fail: higher mean loss |
| HARD_RESIDUAL | .313768877372 | 2/6 | Fail: only1.35% mean improvement and insufficient wins |
| DIRECT_SEMANTIC_REPORT | .870585262588 | 4/6 | Pass |
| PLAIN_CONTEXT | .526015004593 | 5/6 | Pass |
| ZERO | .836629044595 | 3/6 | Fail: insufficient wins |
| NU_BOUNDED_MEAN_DIAGNOSTIC | .313061996832 | — | Nonprimary |
| Q_BOUNDED_MEAN_ABLATION | .309430157101 | — | Nonprimary, dependent on candidate |

Each rival required positive MSE, candidate strictly lower and at most90% of rival MSE, and at least4/6 strict patient wins. Improvement over plain/direct and mean improvement over ZERO are retained. They do not satisfy the unchanged conjunctive gate.

| Patient | Observed gradient | Candidate prediction | Candidate loss minus ROW loss |
|---|---:|---:|---:|
| A1 | −.021674977 | −.037615073 | +.000057111 |
| B1 | −2.178103052 | −1.330704401 | −.000777855 |
| D1 | −.484087751 | −.466568252 | −.000968259 |
| E1 | −.144349868 | +.790636528 | +.543379779 |
| F1 | −.136407037 | −.363214252 | −.009626259 |
| G2 | +.037240337 | −.424243633 | −.055184013 |

Mean candidate-minus-ROW loss is+.0794800838962. E1 outweighs improvements elsewhere; rival configurations differ, so this is not an isolated causal intervention on global mass balance. Four of six measured gradients are below the fixed working2SD margin, and all remain in V. The working variance assumes conditional Binomial sampling and independent sites; it supplies no biological dispersion, risk calibration or clinical threshold.

## Saved-field diagnosis and next mechanism

An exploratory decomposition uses only existing selected candidate native fields and the unchanged operator. On A1 the pure slope is−.016502, residual contribution−1.457934, preclip slope−1.474435 and deployed slope−.037615. On E1 pure SOFT is−.035283 versus same-packet ROW−.035848; residual contribution+1.314262 gives preclip1.278978 and deployed.790637. Clipping reduces E1 distortion. On F1 the residual contributes−.495246 and clipping+.209369.

These observations show a substantial fitting/deployment clipping difference and residual-dominated slopes. They do not identify why the held-out comparison fails. Direct pure-coupling effects are small at the selected configurations; indirect effects on training and selection remain possible. A1-based tuning interacting with clipping is a prospective hypothesis, and no matched same-configuration outer learner intervention was run.

Two independent scoped construction routes are now producing one equation-level revision or reasoned closure each from the actual result. Originals freeze before cross-criticism. Any selected revision needs a changed assumption, strongest equal-information rivals and a new finite prospective source/role/menu/gate/resource card. This closed card supplies no further fit, seed, threshold, patient filter or retry.

## Verification, resources and limits

Independent saved-output audit accepted all89 source locks, all416 journal-bound NPZ hashes, 310 fit identities,72 selections,288 inner options,344 predictions,80 requested patient-arm slots and all22 counters. Independent count/operator arithmetic differed by at most5.55e-16; loss discrepancy at most3.55e-15. Reconstruction of72 selected saved forwards gave native field error at most3.25e-19 and report error at most4.44e-16. Full transport matrices and inner coefficients were not saved; this is not fresh KKT or training-normal-equation reproduction. The metadata loader incidentally recomputed descriptive coordinate affine diagnostics, unused by predictions. No learner/PCA fitting, transport, optimizer, projection bisection, bootstrap or runner replay occurred in the audit.

All310 fitted models returned CONVERGED. Actual numerical work included15 PCA fits,113 reference preparations,164 soft and164 hard solves,108 bias optimizer tuples plus36 final validations, and418 ridge solves. Saved startup checkpoint wall146.453s/CPU19.109375s, OS peak working set919,941,120B; actual post-exit inventory423 files/10,430,593B. Exclusive process exited0. Limits1800wall/1200CPU/2GiB/32MiB passed; boundary guards do not establish hard preemption or independently measured final-exit resource totals.

HER2ST is one adaptive source with externally supplied pathology, unknown encoder pretraining overlap, variable feature catalogs and unverified capture/spatial dependence. E–H values are now seen development material. Ncal0, untouched confirmation, physical assay savings, biological immune-exclusion, clinical effectiveness and the full N3 contribution remain unsupported.

## Provenance

- Card: experiments/M1_SOFT_REFERENCE_REAL_V1/card_v001.json, SHA256 ecb148f4c98f9dbdf1cea371c61ce77e6cfd8514a24d57b6008a00e374decc90.
- Actual summary: experiments/M1_SOFT_REFERENCE_REAL_V1/run01/summary.json, SHA256 c4d6f1b19c41dafb9e4f7233351cea93ff81ba9106ecc3c56c55d46065e82a67.
- Audit: workstreams/method_innovation/reconstruction_20261001/SOFT_REFERENCE_REAL_AUDIT_v001.md SHA256 591dd10928b5255a98b21e36402ff80c1d45d2c2c6f112561527001c6a912574; companion JSON38521263a3b6d7b25aea1d9f032fcecd48070e4ee3dd54ea585c699e2f10fa43.
- Exploratory diagnosis: ROOT_SOFT_RESULT_DIAGNOSTICS_v001.md SHA256 06fa476a097b364fa0aa109e761504ec62b3600a5c3f717c79dc4043780e97b3; companion JSON9888e17394c16ca83728191b98054df652238c929341acca432b8480ac60f0dd.
- Final sources were privately synchronized at630a9bd8bfdff7163a49160f6b14144be0a93e97 before invocation. Result/audit synchronization is recorded separately after exact remote verification.
