# Guarded mean correction: prospective object and comparison specification

Status: D137 S4 computational entry is incomplete. This specification fixes the
method object, cached-data contract and evaluation before any new real input is
parsed. It is not a scientific card or execution release. One engineering
RESOURCE invocation closed after two attempts: guarded mean accepted, hardmax
rejected its fixed primal/weak-dual-gap check. The third slot is closed. Final
source acceptance and real resource/numerical caps are NULL.

## Question and scope

Does a conventional mean correction constrained to each fitting patient's raw
baseline-relative report interval provide a meaningful finite-estimator
increment beyond ordinary mean, its continuous clipped shrink, and direct
hard-max relative correction, under the same full affine field and native trust
region? Existing relative-DRO V2 improved average squared report error by
40.96% against ROW, but only two of six patients improved. All selected V2 fits
already had negative fitting report excess. Training guard safety therefore
does not explain the four held harms or establish transfer.

The task remains measured CD3D+TRAC counts divided by the complete published
section feature-catalog total. The report is beta=5000*a'y on the original
image-defined depth/support. Six fixed primary patients A1/B1/D1/E1/F1/G2;
C1's required low-library row and H1's missing image operator remain primary
unavailable. Complete native fields are still required for all eight. This is
one repeatedly adaptive HER2ST source, with unconfirmed patient independence
and unverifiable pathology-encoder pretraining overlap. ncal=0; no independent
confirmation or realized acquisition-cost evidence is supplied.

## Shared field and fitting objective

For sorted fitting set F, consume the frozen strict F-minus-p clipped
ROW(.5,.01) residual sufficient statistics. The feature vector has all773
coordinates: intercept,768 image embeddings, depth with non-anchored NaN
replaced by0, anchored tumor, tumor and stroma. Means/sds, sigma and c_F are
the exact saved F-only objects. No PCA, fitted nuisance model or target-RNA
feature is constructed. Every coefficient, including intercept, is penalized.

Native excess q(w)=w'Hw-2h'w. For each available fitting report,
z_p=T_p w and E_p(w)=z_p^2-2r_p z_p. The candidate minimizes

    mean_p E_p(w) + lambda*||w||^2

subject to q(w)<=0 and min(0,2r_p)<=z_p<=max(0,2r_p). Exactly zero r gives
equality; near-zero values are not rounded. Positive ridge and zero feasibility
give a unique exact convex primal. Finite multiplier attainment is a separate
issue. Numerical source acceptance needs original-coordinate feasibility,
valid inequality/free-equality multipliers and a global weak lower-bound gap,
including solve, assembly and floating spectral errors. Failed acceptance
means computation uncertainty, with no silent zero fallback or changed
tolerance. The immutable exact-h0 support/null branch is explicitly limited by
its recorded numerical support tolerance.

Mean has the same objective and native trust without report bands. Its
coefficients/objective come from the immutable existing mean implementation;
the new package additionally requires the bounded original-coordinate
certificate. Hardmax minimizes max_p E_p(w)+lambda*||w||^2 under q<=0,
with a true zero-allowed simplex dual and no entropy. It is a required strong
opponent, not an efficacy result already obtained. Generic small QCQP/epigraph
solutions are correctness oracles only.

At deployment, one field is raw=B_clipped+alpha*sigma*Phi_F*w and
field=clip(raw,0,1). Candidate/hardmax alpha=1. A and the observed report beta
are evaluator/tuner inputs; they never condition a fitted field. Raw fitting
report bands do not guarantee signed clipped-report or held-patient safety.

## Exact cache and scoring contract

CACHE_CONTRACT_ADOPTION_v001.json binds84 independently byte-verified inputs:
all15 F-statistic roles,16 unique tuner/outer baseline pairs, eight image-only
encoder/geometry inputs and lineage metadata. Production numeric use would
open15 statistic NPZ,16 baseline NPZ and8 encoder NPZ (39 unique), with8
geometry JSON. The adapter requires exact source/policy/full-F/order/ID/schema
joins and original report-operator hashes. Frozen count-row presence belongs
only to original support metadata, never a new covariate. No truth vector or
validity/library feature is reconstructed; no fake FitTruth, old card
validation, original count-gzip read or baseline fit/forward is allowed.

All arms share the exact saved scored observed_gradient beta. New predictions
use5000*(a @ field) in the common float64 reduction expression. The old unscaled
fractional shrink-target bits were not separately saved. The new prospective
continuous shrink therefore optimizes in saved-beta units directly; it does
not claim bit-identical replay of an unrun old control.

For each mean tuner field, use its explicit sigma*Phi*w correction packet and
full clipped baseline. Sweep alpha in[0,1] over every sitewise clipping event,
including endpoints and affine roots. Smallest alpha wins exact analytic ties.
Float64 event sums/roots have ordinary numerical error; recompute the final
field and beta with the common evaluator and retain analytic-to-actual loss
differences. No target tolerance, near-zero rounding or endpoint substitution.
Retain tuner alpha in the selected outer refit.

## Tuning, opponents and fixed utility gate

All arms get exactly four lambdas .001/.01/.1/1. Canonical first index wins
exact score ties. For held A1 use tuner B1; for every other held use tuner A1.
Exclude held/tuner from inner F6; exclude held from outer F7. This yields seven
unique inner and eight outer statistic roles. No held label determines lambda
or alpha. Mean and shrink share exact fitting/configuration models; outer
configurations can differ, so complete comparison needs at most36 candidate,
44 shared mean/shrink and36 hardmax fits (116 new fits, zero baseline fits).

Complete all eight candidate fields, then apply the necessary audited tuned
ROW gate. Against each required rival, candidate mean MSE must be strictly
lower, at least10% lower when rival MSE is positive, and achieve at least4/6
strict patient wins. The rivals are AUDITED_TUNED_ROW, MEAN_TRUST_CORRECTION,
CONTINUOUS_SHRUNK_MEAN and DIRECT_HARD_MAX_RELATIVE_CORRECTION.

If the necessary ROW conjunction fails, close the candidate/menu and leave
the three fresh controls NOT_COMPUTED_UNKNOWN. If it passes, compute the three
controls within the same prospective invocation and require the conjunction
against every rival. An uncertified configuration, changed role/availability
or cap exhaustion means computation uncertainty. No exclusion, changed
support, larger menu, lowered gate or retrospective rescue.

## Finite computational package and remaining entry

One NEW package:24 fit/mock correctness callbacks (B12,C0,root4,reviewer8),
four additional small generic oracles, two shared computational repairs, and
one RESOURCE invocation with at most three fits. Actual at this checkpoint:
B8+root4=12 callbacks; two oracles; repair1; C12 synthetic NPZ opens/49 keys and
zero fit callbacks. The one RESOURCE used two fits, one accepted and one
rejected, with two forwards. Its exact peak memory is unavailable because the
failed-process handler did not persist it. This is partial engineering evidence
and cannot be reported as a complete successful resource measurement.

Next: independent source/failure diagnosis; allocate at most the final shared
computational repair if justified, with initial bytes and outputs preserved;
necessary bounded targeted correctness; explicit independent acceptance or
closure. No RESOURCE replay is authorized. Concrete resource/call ceilings and
their evidence/limits must be fixed and accepted before private exact source
freeze, a new card, metadata review and one real invocation with zero retries.
The historical D135 repairs/63callbacks/V1ten/V2ninety-three and unused
allowances remain closed. This package grants no third D135 repair.

A successful small comparison would support an adaptive same-class
finite-estimator increment only. It would not establish an isolated guard
cause, independent patient transfer, biology, calibrated risk, physical cost
or fullN3. User final mainline and material data/assay/server/public-release
decisions remain reserved; no automation is recreated.
