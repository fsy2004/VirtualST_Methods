# Joint moment/inference component contract — source only

2026-10-17. This worker owns ONLY `moments.py`, `inference.py` and their two
tests, plus new scoped component evidence. The hub owns population/optimizer/
direct fitting, adapters, final namespace integration and any future actual card.
No actual data/config/run is released or invoked by this component packet.
Source mathematics: `knowledge/research_hub_20261016/query_next_construction_v001.md`,
SHA256 `571a584c30785ac110fefbf09878cd8b1c0410a466641284039554541d164a03`.

## Moment fitting

`MomentImageROI` is H-only: original `CompiledDesign`, actual-edge-ordered X,
feature names/identity, H-input identity and explicit feature contract. Actual
width is52; smaller constructed proof fixtures are marked `constructed_tiny`
and cannot be scientific fitting configurations. It accepts no t. A separate
`MomentTrainingROI` contains full nonnegative training t, an explicit all-observed
edge mask and typed same-source H/training-truth `InputAncestry`. Missing edges
or24-row zero padding reject. An edge-empty training ROI is explicitly unavailable;
one-edge ROIs are legal zero-contrast populations. The outer cohort must retain
unavailable records rather than silently changing the eligible bank.

`fit_moment_shapes(rois, allowed_fit_sources=..., held_sources=...,
evidence_kind=..., options=MomentFitOptions())` requires every declared fitting
source and rejects known fitting/held overlap or ancestry mismatch. Each source
uses all its eligible ROIs equally and learns its own training-only scale

    sigma_s²=mean_R ||P_R t_R||²/max(1,N_R-1).

Exact zero contrast records a zero Gamma/nu/omega model with unit scale solely
to avoid0/0. It does not invent a directional moment. Otherwise source t is
centered/scaled only for training the dimensionless moment shape; the captured
query target and deployment counts remain raw.

For the actual N-edge geometry, form unsigned incidence L with1/sqrt(2) at both
endpoints, `D=diag(1+||X_e||²/d)`, `P=I-11'/N`. Fit PSD Gamma and nu,omega>=0:

    M=P[X Gamma X' + nu D + omega L L']P,
    f=mean_R ||(P t/sigma)(P t/sigma)'-M||F²/max(1,(N-1)²)
      +||Gamma||F²+nu²+omega².

The objective uses actual variable-N matrices; nonexistent edges are not labels.
Gamma/scalar analytic gradients use the Euclidean product norm, Frobenius for
Gamma. Zero initialization, PSD eigendecomposition/nonnegative scalar projection
and quadratic-majorization backtracking are deterministic. The safe initial
Lipschitz bound includes the full symmetric-coordinate operator norm; subsequent
trial step doubles up to1/2 and halves at most40 times to satisfy majorization.

At each accepted point the projected-gradient normal-cone residual v gives the
numerical bound `gap<=||v||²/4` for strong convexity2. Stop at
`gap/max(1,abs(loss))<=1e-6`,2000 accepted steps or60s per source. Shorter caps are
allowed only in constructed proof configurations. Time is checked between finite
native operations; actual elapsed work and the feasible last accepted iterate
are recorded. No extra steps or silent extension occurs. Unresolved iteration/
time/backtracking status remains unresolved, not an exact optimum. The bound is
floating-point numerical evidence, not interval-certified arithmetic.

`MomentState` exposes source models and actual source scales, parameter/hash/
ancestry/geometry records, loss/gap/status, accepted/rejected work and costs.
Each returned source model counts one fitting object/two learned components
(source scale and constrained moment regressor). Projected-gradient steps are
separate from AdamW/FW. State total time also charges final validation. JSON/NPZ
save/load verifies metadata, array bytes, parameter/model identity and current
moment implementation hash; no pickle is used.

## H-only prediction and matched diagonal control

`predict_moment_shapes(state, image, diagonal_control=False)` accepts the distinct
H-only type and returns immutable source->N×N raw dimensionless contrast matrices.
It never receives t, normalizes a target scale or trace-normalizes the optimizer
scenarios. The root optimizer owns its prescribed shape normalization/delta guard.

The diagonal control is `P diag(diag(M_UNPROJECTED)) P` from the SAME fitted
Gamma,nu,omega. It is NOT `diag(P M_UNPROJECTED P)` or a new fit. Full and diagonal
predictions preserve the original edge order; an empty H-only geometry returns
empty matrices to accompany its unavailable query record. No risk matrix is
post-hoc projected onto PSD at prediction: projection occurs on fitted Gamma
as the specified constrained algorithm only.

## Joint endpoint inference

`prepare_joint_request(population, solution, state_index=... or seed=...,
image_context=..., direct_model_identity=...)` binds the actual H-derived law,
source/query/native state and optional H/direct identities BEFORE counts.
`acquire_joint_endpoints(..., provider)` consumes exactly one request attempt,
including failure, and accepts only old typed `EndpointCounts` on exact S/six
genes. `estimate_joint_query` accepts no provider/full matrix. It revalidates
the law content/fingerprint, finite constraints and request/observation contracts.

For b=0 it returns `sum_e a_Se t_e`, a finite nonnegative raw convex combination
of the observable original edge values. It does not clip, renormalize rows or
change the denominator. Census returns the exact observed mean over all active
edges; isolated catalogue vertices require no extra RNA. Edge-empty queries
have an explicit unavailable result rather than fabricated zero. A lawful
`REFERENCE_ON_CONSTRUCTION_FAILURE` remains deployable while preserving its
unassessable modeled-risk receipt. Exact design expectation and finite mass
tolerances remain distinct; no oracle variance or iid confidence interval is
reported by inference.

## Same-input363-column compiler

`direct_features(population, solution, request, observation, H_context)` consumes
the SAME S and only its counts. H context is fixed PCA8 over the base geometry,
including isolated H/catalogue slots. Native slot=4*y+x; horizontal edge=3*y+x,
vertical edge=12+4*y+x. Columns are:

- intercept1, all128 per-position H entries,16 catalogue and16 assay masks;
- all96 observed per-position six-gene values,24 edge-occupancy/24 observed-edge/
  24 observable symmetrized t fields;
- candidate and declared-reference readouts at this SAME S; observed A/B sums,
  their squares/product5;
-24 candidate a coefficients in original edge slots; N,|S| and p_S.

Total363. Mask-accompanied zeros outside S are feature fill, not observed RNA
zeros. Reference readout q_ref/p_ref is lawful at S but has no new claim of
unbiasedness under the different candidate law. Compiler identity depends on
column/slot/PCA semantics, not individual ROI/q/law/moment IDs; actual law
fingerprints/provenance remain separate. A future direct fitter/wrapper must
honor census known-T loss/prediction and original source/ROI/p weights.

No direct fitter, actual adapter, CLI or scientific run is added by this worker.
The hub owns those modules and the single final namespace integration. Old
configs, old83/14 checks and executed archives are not resumed. All source/ROI
ancestry remains a checked declaration rather than proof of patient independence,
upstream QC, encoder nonoverlap or physical assay cost. No utility gain follows
from the constructed tests.
