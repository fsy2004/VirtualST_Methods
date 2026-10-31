# Complete bounded Poisson count-field operation — constructed V040 variant

Both full goals remain **ACTIVE_UNPROVEN**. This implements the whole-owner's
final staged rule with ROOT's fixed-grid simplification. It is not an NB
implementation, selected mainline, novelty certificate or scientific benefit.
The frozen ORIGINAL14/full197 adapter now passed ONE authorized tiny constructed
qualification; real input/resource/usefulness remain unexecuted.

## Finite law and actual APIs

`CoreH(ids,positions,x)` contains H only; `CoreCounts(h,source,y,mask,assay_id=...)` adds
fitting native counts. `fit_core(fields,panel,spec=...,teacher_enabled=True)` is
a complete unknown-emission teacher/native fitting operation. Set
`teacher_enabled=False` for a separate clean same-capacity native removal.
Both fit entry points now accept optional `teacher_bundle=...`. The clean route
rejects any supplied bundle before updates. This is teacher reuse, not trainer
resume. Query requires no bundle.
Every explicit assay ID declares a COMPLETE H field/slide. Duplicate assay IDs
fail closed: fragments of one assay must be joined before inference, so they do
not silently receive independent scale draws. D is shared within that complete
assay; `source` separately specifies the patient/group weighting unit. Multiple
complete assays may share a patient source. The actual adapter takes assay ID
from the full H field ID and retains both units in fitting provenance.
`fit_full_countfield(fields,contract,original_shared_front,...)` precomputes the
actual frozen ORIGINAL14 `FullHEncoder.derived` normalized2312 plus declared
relativeXY2314 exactly once per field through the existing `_features` helper.
It rejects a nonoriginal tail or mismatched original fitting normalization.
There is no old pooled768 facade, new encoder, or trained-tail claim.

H potentials are linear in the full descriptors. The new default interaction
family is explicitly `full_symmetric_centered`; `potts` is the named removal and
legacy family. Three H-only edge features multiply full K-by-K matrices B_l,
each symmetric, row/column centered and Frobenius-bounded by b*sqrt(K-1).
`interaction_bound` b is separate from the unary/mix entry box. The projection
is exactly C*sym(A)*C followed by per-feature radial norm projection, C=I-11'/K.
Entrywise clipping and a PSD-only factorization implement different families.
Fixed positive anisotropic geometry metrics construct stable-ID
MSTs. Frontier Prim maintains one best incoming edge per remaining node, preserving
the exact historical `(distance,parentID,nodeID)` tie rule. It uses O(R n²)
time and O(n²) distance storage, not the former cubic admitted-cross-product
scan. Independent tiny tied/coincident cases retain the original scan as oracle.
There are no count-adaptive trees or hard cuts. Root only schedules messages:
exact two-way tree sum-product gives identical logZ and node/edge beliefs for
every root. Every tree has its own normalizer and a learned global mixture alpha.
Edge distance uses the H-only median nearest-positive support-distance unit;
otherwise ell1 in raw pixels would silently erase interactions. This is a
computational unit, not inferred physical capture size. All-coincident geometry
uses an explicit unit1 fallback. Topology tie/discontinuity limitations remain.

Full matrices initialize as a_l*C using EXACT old scalar seed draws; unary,
mixture and emission starts are identical, and the non-Potts residual starts at
zero. Base interaction penalty is theta_ridge*sum_l||B_l||F²/[3(K-1)], exactly
theta_ridge*mean(a_l²) on the Potts line. Optional orthogonal-residual shrinkage
has its own declared EXTRA coefficient (default0), without duplicating the Potts
norm; at default the residual already receives the same normalized base ridge.
K2 is exactly the Potts space; K1 bypasses interactions and the K-1 denominator.
Teacher/native projected trials apply this matrix projection, not an entry box.
For a fixed count-posterior q, prior edge expectations in the H GEM derivative
are weighted by COUNT-posterior tree mass q(t), not the H-only prior alpha(t).
An independent full-joint enumeration verifies that distinction.

Full matrices encode class-specific statistical regime compatibility: under
fixed local unaries, one neighboring regime can favor regime1 over regime2,
where Potts equality/inequality interactions tie them. Count-field posterior
pair moments can learn these initially zero residual directions. This does not
identify cells, communication or biological compartments. A contextual unary or
same-information generic can represent the same query mean; more parameters are
not a novelty or usefulness argument. Full residuals can add variance with few
independent sources, and same-teacher contextual controls remain necessary.

The positive shared-field scale grid and prior are FIXED, normalized with E[d]=1.
There is no learned-pi/rescaled-grid M-step. For each current teacher table cT,
`A=maskedY @ log(cT)'`, `B=mask @ cT'`, `N=sum(maskedY)` are contracted once per
E evaluation and reused over all tree/scale passes. Full missing rows contribute
zero emission; observed zeros retain negative-rate information. The full
posterior retains `(tree,scale,Z)` through globally normalized component weights,
node and edge marginals. State totals are unrestricted within declared positive
bounds; `P(Z|H,N)` is never replaced by `P(Z|H)`. Scale/state aliases remain:
proportional state means at different scales can yield the same conditional
count law. No biological capture or cell-state identity is inferred.

## Teacher and native transactions

COUNT is the authoritative shared-teacher producer and validator:
`prepare_teacher_bundle(fields,panel,spec=...)`,
`validate_teacher_bundle(bundle,fields,panel,spec)` (also `validate_bundle`),
`fitting_identity`, `teacher_relevant_spec`, `teacher_targets`, `producer_sha`,
`fingerprint` and `digest`. The shared schema is
`d405.countfield.shared_teacher.v040`. No contextual/GNN import is introduced.
The GNN owner must delegate its former duplicate helpers to these functions
before claiming actual same-teacher consumption across arms.

The private bundle signs COUNT source bytes, runtime, ordered panel, descriptors,
positions/support IDs, complete assay and patient source units, masks and ONLY
observed values, teacher-relevant spec, thetaT/cT, anchored prior, targets and full
report/work. Native_* settings and gene_block are excluded from teacher-relevant
identity: the latter only partitions independent per-gene anchor reductions.
Shared backtracks remains teacher relevant. The stored `teacher_spec` is this
normalized teacher-only subset; native cap/ridge/work must still be supplied and
matched separately by consumer/contrast rules. Full source-byte changes invalidate
the bundle even if a particular edit seems teacher-irrelevant.

Private qY targets retain tree masses and conditional node/pair marginals of the
complete count posterior; pT0 and private full H priors come from the same frozen
thetaT. Zero-posterior-mass tree conditionals use a valid H-prior fallback with
exactly zero mixture weight, without an arbitrary absolute denominator. This
does not claim that qY's scale-marginalized joint is one tree Markov distribution.
The candidate consumes full H-only priors for its original augmented KL.

Internal fitting prepares exactly one bundle. External fitting validates first,
takes an owned detached copy and starts from that SAME thetaT/cT/trees/anchors,
without calling fit_teacher. Internal output returns the canonical bundle;
external output references the caller's canonical artifact by identity rather
than returning another full report copy. Full teacher report/work is stored once
in that bundle. Per-arm reports show actual local teacher fit calls, charged full
teacher-cost equivalent, shared-once work identity and the amortization rule
`shared cost / number of qualified consumers in the frozen contrast`. That divisor
is not invented before a contrast is frozen. External reuse is not free warm-up.
Native state stores bundle/fitting identity strings only; qY/cT/private full priors
are excluded. Mutation/identity mismatch fails before native or teacher updates;
validation itself returns an owned snapshot. Content hashes detect accidental
mutation/provenance mismatch, not malicious self-re-signing: a real study must
freeze the canonical bundle_identity. No resume/deadline/callback claim is added.

Teacher fields use exactly `a_s=1/(number_sources * source_native_supports)` in
BOTH emission and H blocks. Missing-count H supports remain in this denominator.
The default `gamma_policy='anchored_gene_MODE'` computes ONE fixed fitting record
before initialization/EM. Using the SAME teacher weights, `e_g=sum_f a_f sum_i M`,
`mu_g=sum_f a_f sum_i MY/e_g`, `tau_g=.01*e_g/K`. Every reported gene needs e>0.
The penalty is `sum_kg tau_g*(c_kg-mu_g*log(c_kg))`: proper Gamma shape
`1+tau_g*mu_g`, rate tau_g. Mu is its penalty MODE, not its distributional mean.
Epsilon is fixed for the operation, positive and persisted; no tuning grid or
responsibility-dependent anchor refresh is performed. Private provenance retains
the panel, e/mu/tau, exact complete-assay/source weights and policy. These
count-derived anchors are excluded from deployment state.

The exact bounded cT update is `(U+tau*mu)/(V+tau)` clipped to the declared box,
where U/V are the full-posterior weighted counts/scale exposures. Initialization
uses the same weighted state-partition counts/exposures and prior units. After
its seeded perturbation, wholly observed-zero genes are restored to the positive
numerical floor; this is not a claim of exact zero Poisson expectation.
`legacy_fixed` retains the valid declared shape1.01/rate1e-4 penalty. Its balanced
K8, e1, d1 all-zero proposal is `.01/(1/8+.0001)=.079936...`; thousands of zero
genes therefore create false teacher-library mass under those units. The
anchored proposal is floor1e-5. This repairs a default scale convention, not an
invalid Gamma density or a demonstrated scientific improvement.
All genes and masks participate. Original weighted marginal NLL plus explicit
Gamma/theta penalties guards each retained emission and H proposal. H minimizes
the detached full-posterior expected tree CRF NLL per support, with no division
by G, and also requires original marginal-objective nonincrease. Its finite
backtracking retains every rejected trial in reports. These are block GEM
operations; finite work and unchanged objectives do not imply convergence.
The objective and proposal both use the same fixed new prior. Fractional source
weights explicitly multiply FP64 mask sums: an independent initializer oracle
found and repaired default-FP32 promotion of integer exposure sums (~3.6e-8 error).
Two failed constructed attempts and the correction remain in the receipt.

The native student starts at the fitted teacher H prior. It has a DIFFERENT
all-gene bounded nonnegative table cN. The teacher table never enters native
refitting or saved query. Native loss uses original source-entry masks/weights
and ridge/G. For fixed H-only marginals, gene-blocked exact quadratic moments,
an eligible unconstrained solve and finite projected steps produce cN with a
guarded conditional excess certificate. A tiny independent active-set oracle
checks that bound against the actual integrated native objective.

Student H trials hold cN fixed, differentiate the complete H-only tree marginals,
and require native nonincrease plus the predeclared augmented KL constraint.
This is EXACT `KL(p_teacher(tree,Z|H)||p_student(tree,Z|H))` per support, with
the teacher H-only prior frozen and identical saved tree identity retained.
It is not the intractable KL after discarding tree identity. An example with
identical state-mixture laws but different tree weights proves why this
distinction matters. Acceptable H trials then refit cN and recheck native loss.
No arbitrary teacher-NLL mixing coefficient substitutes for the constraint.

`CountFieldNative.state()` plus `CountFieldNative(state)` is a weights-only-safe
persistence contract. Only frozen original adapter/scalers/recipe, student
potentials, cN, panel, tree/bounds/grid policy, seed and compact provenance are
deployed. The private teacher checkpoint is returned separately for fitting
provenance. `predict(H,target_ids)` computes all native supports, integrates the
H-only tree mixture, returns `gamma @ cN` using E[d]=1, then slices IDs. Count
objects are rejected; no query total or private posterior is required.

## Verified scope and unresolved joint

The current shared-bundle revision passes105 pure CPU1-thread properties in2.740s,
peak442466304 bytes (<0.8GiB). Prior31/33/49/79 source/check/result identities and
the historical adapter9 metadata remain in `prior_evidence`, without a
copied version tree. The anchored-Gamma functions' AST identities are unchanged
from the accepted prior repair. Independent
enumeration covers n4/K2 and K3/R2/Q3 partitions, node/edge beliefs, full joint
tree/scale/state posterior and every root. Checks also cover total-state
noncancellation, augmented tree KL, exact marginal/expected-CRF gradient identity,
uneven source/mask weights, Gamma emission GEM, native transactions and independent
box-optimum excess, clean direct removal, zero counts/missing rows, H-only query
and weights-only roundtrip. New checks cover symmetric-centering/radial projection,
indefinite matrices, state permutation, unary/edge gauge, matched Potts seed and
penalty embedding, K2 equivalence/K1 bypass, count-posterior-tree-mass gradients,
learning a non-Potts residual from zero, strict full/legacy schema and matrix
validation. The pure phase reads no models/original14. The two prior precision
failures remain recorded; this extension had no failed execution attempt.
Deliberately invalid inputs fail closed and finite rejected optimization trials
remain in fitting reports.

The preserved separately authorized ONE fullK3 actual adapter qualification passed9
properties in3.939s on CPU1, peak845262848 bytes. The authorized loader read14 original image-only
members/28359424 file bytes once. Existing full-H fixture roles and ALL counts
were constructed, with two complete slides,5 supports,3 panel genes,11 observed
entries, an all-zero gene and an absent-count H row. It executes full2314/fullK3
unknown-emission fitting, preserves the original tail and exact saved normalization,
rejects a wrong training boundary before a second valid fit, and verifies actual
new-FullH all-node query/ID slicing, frozen query tail and weights-only roundtrip.
Saved deployment state excludes raw counts, cT and private q/teacher fields.
The earlier abd567 legacy adapter9 remains scoped prior evidence. The shared
seam keeps CountFieldNative/query and adapter save/restore ASTs unchanged. The
full fit adapter differs ONLY by explicit bundle argument, clean-ancestry guard
and forwarding; removing those yields the exact preserved function AST. No
model/original14 test was repeated for this seam. Both prior and shared revisions
have no real prefix/RNA reads, real fits or resource/20% qualification.

New consumer tests prove internal teacher preparation and independent preparation
plus external candidate use produce exactly equal thetaT/cT/final state. A trap
forbids any fit_teacher call in repeated external consumers. Mutation, producer,
teacher spec, gene order, mask, observed data, H/coordinates/IDs/assay/source changes
reject while native-update code is trapped. Native-only budget/penalty/cap and
gene-block overrides are allowed; unobserved masked numeric contents do not enter
identity. Clean routes cannot inherit the bundle. Caller bundle remains unchanged
after consumer state/checkpoint edits; private bundle weights-only roundtrip
validates. This closes the COUNT consumer seam, not the still-pending GNN wrapper
delegation or any real benefit question.

An explicitly INVENTED fixed-unary two-node witness has target states1/2 tied
under every Potts coefficient while B=.3*(1,1,-2)(1,1,-2)' yields P(1)=.71095.
With fixed state means, independent Poisson moments verify excess mean error
`(p-.5)^2||c1-c2||²`, the irreducible Poisson floor and the added mean-one shared
scale variance floor. Its illustrative ideal fraction is about.104, not20%,
and is not a fitted-data improvement. Contextual unaries/generics can match the
same mean. This is a conditional capability witness, not a scientific result.

Focused new tests independently enumerate full posterior U/V, verify anchored
penalty derivatives/box optima, weighted pooled and seeded-initializer moments,
gene blocks, state permutations, source/support replication units and fixed-q
gene expansion. They explicitly show that repeated genes change full posterior
evidence; anchor algebra does not authorize pseudo-replication. Anchors stay fixed
in private teacher provenance; identical supplied theta/cN yields unchanged
native objective/refits and KL across prior policies. Epsilon0 is rejected so
the anchored prior remains proper. The positive zero-gene floor mass is reported
separately as G_zero*lower per support; cN can still be exactly zero.

Anchoring pooled count modes assumes the masked fitting mean is relevant: it
does not correct MNAR observations, source-dependent biology or scale confounding.
Rare states can be shrunk too strongly toward pooled mu. The normalized convention
keeps roughly fixed shrinkage as source number grows rather than a vanishing
ordinary unnormalized Bayesian prior. The stricter held-c native trial can stall
before jointly profiled progress; neither prior repair nor a cN certificate proves
joint/native-H stationarity. Same-teacher controls must receive this prior or
matched fitting opportunity. Full pair directions require independent-source
information; confident RNA posteriors or abundant spots do not establish that.
Potts can win when additional pair directions are weakly identified.

This first implementation stores full component edge marginals and autograd
message graphs: worst-case posterior storage is O(RQ n K²), not a claim of the
whole-owner's ideal streamed O(RQ n K) implementation. H-only median distance and
edge-feature preparation are still recomputed: each prior call additionally pays
O(R(n²+nD)); this slice does not claim a geometry cache or linear whole cost.
Python BP cavity summations can add O(sum_i degree_i²*K) work. Actual full-panel
wall/memory require separate admission; none follows from the tiny adapter check.
Original-tail descriptors are frozen by design. A same-teacher
contextual GNN/native reference, stronger controlled alternatives and grouped
real usefulness remain explicit scientific-freeze dependencies. Exact inference
does not settle them or the required20% improvement.

Current source/check identities and separate pure/adapter receipts are recorded
in the result JSON; earlier31/33/49 identities remain compact prior metadata.

Source SHA256:2be7204f7244aac02b846fd33662f4064059ff98325f232110bd8d878011240a.
Checker SHA256:4cf01b93c0f92fb6254c81d6bc71f28934051bd30c29a37f615932b2e84f329e.
