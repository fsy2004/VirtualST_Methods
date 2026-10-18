# Prospective first native quadratic projection micro

2026-10-18 / D240, continuing D234 and direct user "continue". Source preparation
only until exact final source, NEW card/release and exclusive output are frozen.
All earlier cards/source/results, including fusion -7.84698%, remain closed.

## Question and information

Does positive-quadratic native moment learning with conditional convex-head
projection improve observed native mean prediction at finite total cost over the
same-information frozen positive softplus direct learner? The reference and
same-forward factorized comparisons explain the supported scope. This is a NEW
estimator/training computation; no old cap/rank/data/seed rescue is performed.

Use the same eight repeatedly adaptive HER2ST cases: A1/B1/C1/D1 fit16 supports
each; E1/F1/G2/H1 score32 each. The frozen metadata-only support plans, conservative
patient/source groups and all existing clinical F-H/alias/QC/pretraining limits
remain. One adaptive cohort, not independent confirmation or data-efficiency evidence.

Use the byte-pinned PURE H cache generated before original held-RNA access in
the first fusion run: full actual Kaiko final local/context tokens,1536 dimensions,
fixed W and support order. Copy and verify each NPZ once into this NEW output.
No original pixels/backbone are decoded this cycle. Parent source/card/feature
identities and measured preprocessing are preserved; new cache I/O/validation and
all fitting/prediction/persistence costs are measured. Parent extraction timings
are a subset of parent pre-count wall, not additive. No total-pipeline speed claim.

Each four-fit original count stream is decoded once over its selected-row full
gene universe. Each of five fitting boundaries selects128 genes solely from its
own training patients, by the unchanged observed native mean/intersection rule.
Preserve zero versus missing, original count units and fitting-only transforms.
The final all-fit panel is shared by every arm; each inner panel is rebuilt from
the other three patients. Reference scales/values exclude the whole query patient
before fitting them; no held RNA, target totals or posterior reaches prediction.

## Four arms and finite selection

Exact order and engines:

1. softplus_direct: immutable accepted fused_native_v001 mean architecture,
   gamma0/reference-off, old AdamW learner. This is a direct transfer comparison,
   not a reproduction of an external author's published result.
2. psd_direct_profile: new quadratic mean, reference-off, profiled convex PSD head.
3. psd_reference_profile: NEW CANDIDATE, reference coordinate enabled, profile solver.
4. psd_reference_bp: identical reference quadratic forward, full square B B^T,
   ordinary joint AdamW of B/theta using the SAME compact moments/cotangent.

PSD hidden32, epsilon_m1e-8, fixed-H cosine temperature sqrt32, density ratio map
sqrt(r/(1+r)), deterministic .8on/.2off working-risk mixture. Control menu rho
in {.001,.01}; c_trace.1, nu.001, epsilon_anchor.01, epsilon_rank1e-6 fixed.
Original observed n_p precedes mode duplication. Q0 is the fitting patient-equal
gene-density intercept; trace penalty leaves the intercept unpenalized, ridge
anchors it. Data raw MSE is not gene-standardized. Exact equations/source are in
fusion_next_construction_v002.md and NATIVE_PSD_SOURCE_SLICE_v001.md.

For softplus, the two controls are its existing .001/.01 penalties with gamma0
and reference-off. Its initial mean+.01 convention is preserved; PSD uses its
declared floor/full-rank jitter. Same-forward PSD profile/BP have identical theta0
and Qinit. Source/config/parameter counts and initialization differences are
reported; full factor width and Q-space penalties prevent a crippled control.

Two controls x four LOPO fits plus one final refit per arm =36 actual fit_model
calls if complete. Score on-mode native raw MSE for reference arms, direct/off for
direct arms. Equal-patient average, earliest-index ties; then final refit all4.
All auxiliary head solves/outer trials/Adam updates/caches are charged separately.
Four saved models are not36 optimizers or36 converged models.

## Finite computation and diagnostics

Seed20261017, CPUfloat64 learner, one Torch/OMP/MKL thread. Existing exact server
environment Python3.12.5/Torch2.6.0+cu124. No install/new weights are required.
Fit wrapper45s, core43s. Adam maximum128 updates/lr.003; profile outer maximum4,
head maximum512 iterations/8s per call (inside43s), at most6 halving trials with
eta1 and Armijo1e-4, at most one old-head refinement in the entire fit. No renewed
search after refinement. Source tolerances mean head atol1e-8/rtol1e-5 versus
initial mean objective; actual bounds and statuses are saved. These values are
chosen before new scientific outcomes; essential invented runtime evidence is
checked before final card creation.

Controller2400s, owned supervisor+explicit child-tree RSS8GiB, allocated CUDA4GiB,
sampled watchdog. Preserve latest fully verified finite theta/Q/B/optimizer state
on cap and every attempted/executed/committed cost. Clock caps do not certify
convergence. No fresh expensive post-cap diagnostics. A conditional head gap is
for that same fixed representation/penalized objective; it is not a global neural,
unpenalized-MSE or held-risk theorem. Report actual on/off/mixture training MSE,
head bounds, partial-gradient/outer progress, accepted/rejected solves and costs.

## Fixed primary and saved evidence

Primary: equal-case mean of relative raw-MSE reduction psd_reference_profile
versus softplus_direct. Target around30%, useful minimum strictly>20%; no3of4
gate or automatic strongest-internal-control veto. Retain all4 case MSEs/gains,
dispersion, absolute means and secondary ratio-of-means without primary swap.
Explanations: PSDdirect/softplus, reference/directPSD, profile/factorBP. No pure
mechanism claim from the primary family comparison or post hoc selected genes.

Save all4 model/bank states and reload them for H-only predictions. All16 NPZ
predictions must be saved/pinned/sealed before any held count/header read. Open
each of4 held originals once and persist truth for all arms. Saved-only checker
and independent local saved-array MSE recomputation add no original-RNA/model/fit
calls. Card/release/source/feature/panel/model/result/events/cost/cap identities
are fixed and preserved according to NATIVE_PSD_OUTPUTS_v001.md.

Failure or unknown results remain. No automatic cap/step/rank/seed expansion,
broader validation or old-output retry follows from an unfavorable outcome.
Development construction remains authorized; final scientific mainline and
material resource choices remain user-owned. No physical fine/cell truth,
calibrated distribution, independent confirmation, novelty or journal-grade
claim follows from this finite engineering study alone.
