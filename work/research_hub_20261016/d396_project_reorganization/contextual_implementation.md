# R-C contextual response implementation

2026-10-29 / V036 delegated Sol implementation scope. AUTHORED UNEXECUTED.
No scientific imports, Python checks, invented checks, encoder execution, arrays,
pixels, fitted weights, real fitting, server work or acquisition were performed.
No scientific efficacy or mainline selection follows from this source.

## Owned changes

- `src/virtualst/native_image_learning/contextual_response.py`: new R-C model,
  formation contraction, reproducible initializer and persistence factory.
- This note and adjacent `check_contextual_response.py`: authored computational
  check only. No existing source, canonical record, index or Git state was edited
  by this implementation writer. Root owns integration in `profile_fit.py`.

## Completed operation

`ContextualResponseModel(TotalShapeModel)` retains the same global coefficients,
shared/component total modes, `ShapeOutput`, full-native normalization and exact
Kronecker statistic interface. It therefore reuses actual finite CD and the
existing complete deterministic fitting transaction. The new `model_family`
configuration identity reconstructs through `model_from_config(config)`.

The model predicts bounded log capacity from the complete encoded atom H,
full-scene H summary and component embedding. Each component retains its own
composition, sender, receiver, finite-volume field, immediate contact and full
configuration occupancy. Symmetric conductances reuse the existing bounded
image modulation. Tau and log gain have explicit new bounds. The field is the
existing residual-qualified PCG solve with approximate implicit adjoint; it is
not differentiation through PCG's finite stopping/iteration trajectory.

Response uses bounded beta[S,Q,G], bounded modulation D[S,Q,R], atom/context
tanh h[A,R], and effective unit-column gene loadings V[G,R]. Nonzero random
initialization avoids the zero-factor gradient trap. A lost nonzero loading norm
fails rather than silently flooring. Formed mass is contracted as
`sum_sq coefficients[L,A,S,Q] * exp(beta + h D V - constant)` before capture.
The subtraction is one fixed gene-independent scene-wide constant selected from
the saved response bounds. It cancels from canonical q and avoids overflow.
There is no atom-local state/configuration normalization or clipping. Declared
minimum atom area/canonical denominator are admission failures, not replacements
of invalid values. Rank zero supplies a bounded static S response comparator
under the same capacity/solver conventions; it is not advertised as identical
initialization to the pre-existing unbounded S implementation.

All full state/field/occupancy operands remain. Response materialization is
atom-block x state x configuration x gene-block, shared across components.
Nonreentrant checkpointing recomputes response intermediates during backward;
its attempted block/value visits are counted before its possible early stop.
Formed [L,A,Gblock] is assembled and captured over the complete C0. No dense
atom covariance or A*S*Q*full-G response is constructed. Full-domain denominators
are computed for each gene block, and native/gene subsets are applied afterward.

The fit interface replays complete encoder/fields per profile gene block exactly
as `profile_fit.py` already does. `predict_mean` encodes a complete scene once,
replays the fields per output gene block and detaches every output block before
continuing. It retains the common encoder graph solely to preserve matched
forward dispatch; query runs no backward or optimization. Differentiable
`forward` and `shapes` remain available; a caller retaining their full outputs
also retains their tapes and must budget accordingly.

## Root-owned integration contract

Root reported implementing the factory/pin/regularizer seams during this slice.
Static reading confirms their compatibility; none is executed evidence.

1. `SProfilePredictor.load` locally imports `model_from_config` and reconstructs
   the saved variant before strict state loading. Existing save persists all
   config/state, encoder/scaler ancestry, coefficients, panel, observation and
   fitting/source identities. The actual resolved solver config is saved rather
   than a null default selector. Different query scene/domain/C0 identities flow
   through existing prediction receipts; matching producer recipes still apply.
2. `_source_pins` includes this new module and `pretrained_tail.py` as well as
   the existing sources. Save/load pins must match the final root-frozen bytes.
3. `regularization_loss()` is an effective-D quadratic average with the saved
   strictly positive modulation penalty. Add it once after the full gene-block
   loop in BOTH objective and gradient. Its partial gradient intentionally uses
   allow_unused=True: beta/encoder/field parameters do not enter this penalty.
   The data-gradient path retains allow_unused=False.
4. `SProfilePredictor.predict` must dispatch to
   `getattr(self.model, "predict_mean", self.model)` inside its matched
   enabled-grad dispatch, to release each R-C field/response query tape.

An ordinary static table cannot evaluate this response. The inherited
`profiles` and static `_coefficients` paths explicitly fail on the new formation
object so accidental reuse cannot silently return the wrong estimator.

## Numerical and persistence limits

The new source records true primal residual/minimum-area state-error estimates
and a conservative aggregate adjoint residual/minimum-area estimate holding the
supplied covector fixed, plus existing true-residual/iteration counters. These
are floating numerical estimates, not roundoff-certified bounds. No downstream
Lg/Ldirect or stable-CD-active-set bound has been supplied. Complete gradient
and exact-objective decrease certification remain false.

The existing learner provides deterministic bounded backtracking, comparing
current/trial full finite-CD objectives at the same fixed solver setting and
rolling back/stalling on failure. This source explicitly labels a SINGLE saved
numerical stage. The design's tighter-solve refinement ladder and same-stage
current/trial reevaluation after failed search are NOT implemented by a text
declaration. A root-owned learner amendment is still required for that stronger
contract. No exact finite-PCG derivative theorem is claimed. Existing fitter
coefficient KKT residuals are diagnostics of finite CD, not solved-optimum claims.
CD preprojection-margin logging also remains a learner seam if a later complete
gradient certification is attempted.

Existing predictor persistence is inference persistence. It is not a resumable
optimizer/accepted-transaction checkpoint. No independent duplicate learner was
created here, and R-U was not aliased into R-C: it needs its distinct direct-stock
loss/scale initialization, no canonical prototypes, and a separate supported
fitting/persistence family.

## Authored check and remaining dependency

The adjacent checker creates only invented partition/token tensors if later
released. It exercises response atom/gene chunk equality, full q normalization,
all-parameter first gradients, one response finite difference, R0 gauge algebra,
whole-panel versus split-gene profiled objective/gradient and regularizer count,
actual shared learner fitting, saved subclass reload, new scene/domain/C0 IDs,
and ordered native/gene subset equality. It is authored, not run; no pass is
asserted. Root integration and freeze must precede its execution.

E1 real production/admission remains unmet. Supplied geometry's microdomain tag
and schema validation cannot independently prove a real disjoint partition or
payload integrity. This module neither invents atoms from native crops nor
extracts them. E0 M/F/Q/K7 remains independent. The proposed >=20% scientific
outcome is unmeasured and unachieved.

Read depth: fresh AGENTS, PLAN19.0, engineering-workflow/research-engineering,
scientific-brainstorming/construction-learning, full CONTEXTUAL_RESPONSE design
and amendment (initial combined truncation repaired with targeted reads), JSON
contract; full total_shape, cooperative formation and targeted full finite-CD,
objective/gradient/predict/save/load paths in profile_fit; complete field PCG
and custom adjoint, and relevant core parameter/primitive definitions; encoder
EncodedScene and initialization definitions; evidence/observation contracts.
LEARNING_SYNTHESIS targeted Sections3-7 source/interface derivations were read
through combined output with some outer sections truncated; no whole-history
or new primary-paper reread is claimed.
