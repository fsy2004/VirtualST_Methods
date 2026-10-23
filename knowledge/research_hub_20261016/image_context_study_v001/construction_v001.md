# D340 matched image study construction

Status: SOURCE AUTHORED, NOT EXECUTED. No scientific imports, tests, models,
weights, numeric payloads, compilation or actual training were executed by author.

The explicit z cut retains the v002 positive native-count equations, including
the unbounded linear modulation (the older dense core uses tanh and is not the
literal reference). Head chunks accumulate the full support covector on a leaf
z; one encoder VJP maps that covector to f; old-state image chunk replay maps it
to selected tail parameters. The optimizer steps once after all patient-weighted
cases. Exceptions and deadline overruns restore model, buffers, Adam, Python,
NumPy and torch RNG; actual work counters remain append-only.

The six independently fitted arms are dynamic K4, fixed K4, fixed K7, local
dynamic K4, context-direct width16, and frozen-image context-direct width16.
Root prospectively chose the last as credible primary reference, a newly built
matched baseline, not an official reproduction. No strongest-control hard gate
is added. All cases remain adaptive; >20 percent minimum and approximately
30 percent target remain prospective goals, not measured outcomes.

Fit-only masked-objective optimal constants initialize the common count scale:
mu_g = sum_p(sum_y_pg / total_observed_p) /
sum_p(observed_pg / total_observed_p), floored at 1e-6 for strict positivity.
A patient may have no observations for a particular gene; only a gene missing
across all fitting patients is rejected. Centered
program contrasts preserve the uniform mixture while breaking K symmetry.
The contrast is relative to base_g: base_g * 0.25 * r_k * t_g, where r is a
centered normalized program ramp and t a base-weighted centered normalized gene
ramp. Thus every profile sums to one, the program mean is base, and each profile
lies between 0.75 and 1.25 times base. A rare gene cannot suppress contrast in all
abundant genes. G=1 or K=1 cannot support nontrivial simplex/program contrasts.
S/Helmert D stay nonzero; q is zero but its derivative is live. Exact initial
constant output intentionally gives a head-first update; subsequent encoder
and image learning needs independent constructed verification, not a fabricated
first-step image change. Common tail/encoder state hashes and optimizer-active,
runtime-flag and structurally effective parameter counts are separate records.

Frozen image uses optimizer exclusion and skipped tail VJP while retaining
canonical v002 flags/eval forward behavior. Public save/load remains the actual
v002 implementation; own outer source hashes and manifest authenticate it before
the public loader constructs a model. Each fit is exported, dropped, reloaded,
and predicts H-only scenes. All actual predictions are NPY files; complete
hash/axis/value/model provenance sealing precedes a once-only truth call.
Partial fits export accepted state and return inconclusive without consuming
held truth. Saved-only scoring records every case and patient-equal relative
raw MSE and fit costs. A finite training budget still needs prospective root
freeze after the separate training resource qualification.

The data adapter reads fitting assays only and delays held original gzip
conversion until the truth callback. Exact real source/panel/split/budget inputs
are caller-frozen StudyPlan fields; no actual card or execution is authorized by
this package. Review and constructed execution remain required before efficacy.
Every case additionally requires H_identity equal to the live leased HCase
identity before fitting; this binds original image, geometry and source metadata
even when case/support labels are unchanged.
Outer preflight admits metadata, member count, per-member and aggregate bytes
before streaming file hashes. Public load supplies its existing limits; saved
scoring uses conservative fixed defaults without importing model modules. The
original v002 header/layout/source/flags guards still run through public load.
run_study accepts common_deadline and export_reserve_seconds. Each fit deadline
is the earlier of its arm allowance and common deadline minus export reserve;
factory/prediction/seal/truth admission checks use the shared clock. Expiry is
inconclusive and retains already exported artifacts. Training also checks after
lease-exit authentication, before recording a commit, rolling back an attempt
whose closing verification overruns its deadline.
