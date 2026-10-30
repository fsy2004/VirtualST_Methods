# Independent calibration reconstruction V037

Status: OPEN_CONSTRUCTION; mathematical reconstruction only. No data, weights, scientific execution, source edits, experiment design or validation preparation. The current calibration owner's report and new implementation were not read. Applicable live AGENTS.md, model policy and scientific-brainstorming skill were read. Parent reports FINAL_ACK; ownership remains with parent.

## Fixed object and the limited invariance claim

For each gene, let A[(d,i),m]=a[d,g] q[d,i,g] N[d] h[d,m], with positive q summing to one within a scene, simplex h, and fixed native N. The fitting loss retains the original raw equalgroup observation weights W and native response y. On a fixed eligible scene set E_g with fixed normalized weights w, k=0.5 log(sum_E w exp(2 ell)), a=exp(ell-k). Thus sum_E w a^2=1. This fixes only a global scene multiplier on that reference set. It does not fix column norms, angles, W-weighted norms, or prediction shrinkage.

Example: two eligible scenes, w=(1/2,1/2), one examined design column before calibration (1,2). Both a=(sqrt(3/2),sqrt(1/2)) and its reversal have RMS one. Their unweighted squared design norms are respectively 3.5 and 6.5, compared with 5 at a=(1,1). Ordinary coefficient ridge therefore has different effective shrinkage. Suppressing a's total scale is not a repair of this issue.

For |E_g|<2, a=1 identically at fitting AND query, with zero calibration derivative. Store this branch flag; do not infer it from query availability. For |E_g|>=2, query uses the saved fitting normalizer k and the saved H-only ell map. It does not recompute k or a metric from query outcomes or masks.

## Constructive counterexamples

1. **Collinear basis and diagonal metric.** With W=1, y=1, A=[1,1], lambda=1, regularizer c^T diag(A^TWA)c gives the converged prediction 2/3. A single identical column gives 1/2. From zero, exactly one ordered sweep gives c=(1/2,1/4), prediction 3/4. The full prediction Gram regularizer c^T A^TWA c gives prediction 1/2 with either one or two columns, including after that one sweep. Diagonal normalization is a legitimate different learner, but it treats duplicate columns as additional regularization capacity. Nonnegative collinearity already suffices; no negative coefficients are needed.

2. **Availability-induced metric collapse with a legal simplex.** Two H scenes, one cell each, q=N=1, h_1=(t,1-t), h_2=(1,0). Only scene 1 has this gene's fitting outcome, y_1=1 and W=1. Thus |E_g|=1 and calibration MUST bypass. For A_obs=[t,1-t], lambda=1 and current diagonal metric diag(A_obs^T W A_obs), one sweep from zero gives c_1=1/(2t), c_2=1/[4(1-t)] for 0<t<1. Query at the already fixed unlabeled scene 2 predicts 1/(2t), diverging as t tends to zero. At t=0 an exact null-column skip instead gives query prediction zero: the finite operation is discontinuous. The same first-coordinate problem occurs for the current full observation Gram. A fixed lawful H reference including scene 2 sees that column and avoids that unobserved-direction collapse. If all reference values of a column vanish, full reference Gram alone still needs an explicit null-state convention or positive anchor.

3. **Masks change the prior.** For a fixed column x=(1,2), normalized availability weights (1,0) give x^TWx=1, whereas (1/2,1/2) give 2.5. Calling either a physical H prior hides an availability choice. W can legally define an observed-design-normalized learner; it cannot simultaneously be described as an availability-independent reference geometry. Fixed reference R=(1/2)I gives 2.5 in both cases, while the data term still uses the respective original W. Missingness and equalgroup weighting belong to the declared observation contract, not an implicit claim of universal geometry.

4. **Ridge gates have true ties.** A single-column Q=2, b=0 and c0=0 produces z=0 at the nonnegative gate. The objective has a directional kink as b crosses zero. Autodiff must use a declared convention, e.g. derivative zero at the tie; there is no unique classical gradient there. With nonnegative y and A, zero outcomes and exact zero residual correlations still make such ties possible.

5. **Single-eligible query bypass.** One eligible fitting scene, a_train=1, scalar A_train=1, y=1, lambda=1 gives c=1/2. At a query with qv=1 and ell_query-ell_train=log(2), the correct bypass predicts 1/2. Accidentally activating calibration only at query predicts 1. Storing k without the eligibility branch is insufficient.

## A viable positive repair

Choose BEFORE outcome fitting a finite lawful H reference support, fixed nonnegative row weights R_ref, and a fixed dimensioned positive-definite anchor G_* in the canonical coefficient coordinates. R_ref does not switch with the current observed-gene mask. It may use fixed fitting-available H scenes and predictions q, and must not pull in future query outcomes. Define B(theta) on that support using the same a,q,N,h maps, and

    K(theta) = B(theta)^T R_ref B(theta) + epsilon G_*,  epsilon > 0.
    L(c;theta) = 0.5 (A_obs c-y)^T W (A_obs c-y)
                 + 0.5 lambda c^T K(theta)c,  lambda > 0.

This is a prediction-space penalty with a small declared coefficient anchor. It controls predictions on the reference support, includes cross-column cancellations/redundancy, and has strictly positive coordinate curvature even when columns vanish. It changes the learner; it must receive its own lambda/epsilon/state identity. It is not algebraically equivalent to ordinary coefficient ridge or diagonal observed-design ridge.

A possible dimensioned G_* is diag(B_*^T R_ref B_*), where B_* is built once from fixed q,N, a=1 and uniform h=1/M. If q>0, N>0 and reference mass is nonzero this diagonal is positive. If those conditions are not guaranteed, declare positive physical coefficient units directly; do not silently add a unitless numerical floor. Uniform h is an explicit canonical choice, not a uniquely determined biological prior. It depends on M. A positive anchor breaks exact invariance to duplication/redundant basis expansion; this tradeoff must be stated. For duplicate unit columns and G_*=I, converged prediction is 1/[1+lambda(1+epsilon/M)], compared with 1/[1+lambda(1+epsilon)] for one column.

If strict positive definiteness is unnecessary, epsilon=0 is a separate viable finite operation: nonnull reference/data columns have Q_jj>0; genuinely null columns with Q_jj=b_j=0 are fixed at zero and skipped. Collinear Q may be singular but a fixed finite CD schedule is still deterministic. This PSD variant preserves stronger prediction geometry but can have unbounded coefficients and discontinuity at collapse; it cannot inherit the anchored variant's robustness claims. If Q_jj=0 but b_j is numerically nonzero, reject the invalid state rather than divide by a threshold.

## Exact finite learner, gradient and saved state

For each gene form Q=A_obs^T W A_obs + lambda K and b=A_obs^T W y. Restart EVERY fitting evaluation at the same declared c0, preferably zero. Perform exactly J cyclic sweeps in a saved fixed coordinate order, with no warm start or convergence stopping:

    r_j = (Q c-b)_j                       # current in-sweep c
    z_j = c_j-r_j/Q_jj
    c_j <- max(0,z_j)

With positive anchor all Q_jj>0. Persist c^J for query. A zero initializer avoids introducing an extra coefficient scale. An arbitrary nonzero fixed c0 is a different finite learner; its units and coordinate transform are part of the state.

Retain differentiation through every sweep and every dependency of Q,b,K, including B, h, ell and k. For the just-updated coordinate, under a differential d,

    dz_j = dc_j - dr_j/Q_jj + r_j dQ_jj/Q_jj^2,
    dr_j = (dQ c + Q dc - db)_j,
    dc_j(new) = 1[z_j>0] dz_j             # chosen zero derivative at ties

Here all right-hand c and dc are the pre-update current in-sweep states. This is finite unrolling, not an optimum/envelope or implicit-converged gradient. An outer objective evaluated at c^J must include the dc^J path. Q construction must not detach its diagonal or penalty merely because they resemble a preconditioner.

For |E_g|>=2, pi_d=w_d exp(2ell_d)/sum_E w exp(2ell), dk=sum_E pi_d dell_d, and da_d=a_d(dell_d-dk). Query uses saved k; fitting differentiates the fitting normalizer. Fixed w, eligibility and R_ref have no derivative. At |E_g|<2, a=1 and da=0 everywhere, including query.

For a true positive diagonal coordinate reparameterization S, A'=AS, B'=BS, c'=S^-1c, G_*'=S G_* S, Q'=SQS, b'=Sb, c0'=S^-1c0. The same coordinate order, exact arithmetic, J and gate convention give c'^J=S^-1c^J step by step and identical predictions/outer values. This is coordinate covariance. Holding epsilon I fixed in both coordinates invalidates it. Replacing h or ell changes rows, relative allocation or column angles in general; it is a model change and can change predictions/shrinkage. Neither current diagonal metric nor full reference Gram proves otherwise.

Save: q/v/a map identities and H parameters; E_g and w; explicit bypass flags; k; reference-support/weight identities; G_* and its coefficient units; lambda and epsilon; exact J/order; c0 recipe; gate/null policy; numeric precision; resulting c^J. Query applies the saved coefficient and fitting calibration branch/normalizer. It fits no metric, reruns no CD and uses no outcome/mask to recalibrate.

## Small executable analytic fixture (not executed here)

The following standard-library snippet settles only the finite-CD/geometry joint above; it is not a scientific benefit test. No data or files are read or written.

```python
from math import isclose

def cd(Q, b, J=1, c0=None):
    c = list(c0 if c0 is not None else [0.0]*len(b))
    for _ in range(J):
        for j in range(len(b)):
            if Q[j][j] == 0:
                assert b[j] == 0 and c[j] == 0
                continue
            r = sum(Q[j][k]*c[k] for k in range(len(b))) - b[j]
            c[j] = max(0.0, c[j] - r/Q[j][j])
    return c

diag = cd([[2.,1.],[1.,2.]], [1.,1.])
gram = cd([[2.,2.],[2.,2.]], [1.,1.])
assert diag == [.5,.25] and gram == [.5,0.]
assert isclose(sum(cd([[2.,1.],[1.,2.]], [1.,1.], 80)), 2/3)

# Legal two-scene simplex, one eligible outcome, a=1 by bypass.
t = .01
K = [[t*t,t*(1-t)],[t*(1-t),(1-t)**2]]
Qd = [[K[0][0]*2,K[0][1]],[K[1][0],K[1][1]*2]]
collapsed = cd(Qd,[t,1-t])
assert isclose(collapsed[0],50.)  # query design [1,0]

# Fixed H reference includes both scenes, R_ref=I for simple arithmetic.
# K_ref=K + [[1,0],[0,0]], epsilon=.1, G_*=I, lambda=1.
Qr = [[2*K[0][0]+1.1,2*K[0][1]],
      [2*K[1][0],2*K[1][1]+.1]]
repaired = cd(Qr,[t,1-t])
assert isclose(repaired[0],t/(2*t*t+1.1))
assert repaired[0] < .01

# Finite schedule coordinate covariance, including nonzero c0 transport.
S=[3.,.25]; Q=[[2.,.6],[.6,1.5]]; b=[1.,.8]; c0=[.1,.2]
base=cd(Q,b,3,c0)
Qs=[[S[i]*Q[i][j]*S[j] for j in range(2)] for i in range(2)]
scaled=cd(Qs,[S[i]*b[i] for i in range(2)],3,
          [c0[i]/S[i] for i in range(2)])
assert all(isclose(base[i],S[i]*scaled[i],rel_tol=1e-12) for i in range(2))
assert .5 == .5*1. and .5 != .5*2.  # bypass query must keep a=1
print('analytic geometry/CD fixture passed')
```

Next unresolved scientific joint: the lawful fixed H reference and coefficient units must represent the intended deployment prediction geometry. Mathematics alone cannot choose that reference or establish an improvement. No real pilot or broader validation is prepared by this reconstruction.

## Incremental source review, 2026-10-30

Parent subsequently authorized reading the new amplitude source and tests. This section is that concrete review; the initial reconstruction above preceded those reads. No owner report was read and no source was edited. No executable fixture was run by this independent reviewer. Source files were being repaired by root during review, so findings below distinguish the first-read defect from the observed repair. Root alone owns integration/checks.

The built-in Gram assembly is correct: scene statistics yield K_g=sum_d s_dg (a_dg v_d)(a_dg v_d)^T, b_g=sum_d t_dg a_dg v_d. `prediction_energy` uses full K, not its diagonal, and Q=(1+ridge)K. `coefficient` retains its separate identity-metric prior. The built-in exact-null branch sets a solver-only unit diagonal while preserving the original objective, and zero initialization makes null coefficients remain zero. Nonzero collinear columns need no inverse and do not invalidate the finite cyclic operation. These checks do not establish a fixed availability-independent reference prior: prediction_energy still uses the original W-defined Gram, as declared by the actual formula.

### Defects found and repairs observed during this review

1. **Stale prediction buffers and scalar configuration.** The first-read `parameter_identity` in native_amplitude_operation.py hashed only named parameters. A change to `base.configurations` or `configuration_pairs`, or to `amplitude.rho_max`/a base response bound, changes q/ell while old coefficients and k remain accepted. Exact repair: hash prediction-affecting buffers and operative scalar/configuration state alongside parameters, excluding counters. A reread observed root's state_dict/config/scalar implementation. This fixes the concrete omitted-state paths; do not retain the old parameters-only identity description.

2. **Scaler swap under unchanged groups.** The first-read state contained only fit-group membership and checked only scaler.fit_group_ids. `dataclasses.replace(scaler, mean=tuple(m+1 for m in scaler.mean))` preserves ancestry/recipe but changes every normalized H input; predict accepted old c/k. Exact repair: save a canonical hash/full dictionary of scaler.to_dict(), compare it on query, and bind the exact ordered fitting scene IDs during fitting. A reread observed these repairs in root's source.

3. **Constant regularizer raises for legal contextual response_rank=0.** NativeContextModel.regularization_loss returns a constant zero tensor in that configuration. Unconditional autograd.grad(...,allow_unused=True) still raises because the output has no grad_fn. Exact repair: if regularizer.requires_grad is false, use None/zero gradients for every supplied parameter; otherwise differentiate normally. Root's reread contains this branch. Existing first-read consumer test used response_rank=1 and could not expose it.

4. **Custom metric direct parameter path was omitted.** A custom builder may return gram+alpha I with alpha a supplied trainable parameter. The original replay took covectors only with respect to detached scene-statistic leaves, so alpha's direct objective/CD derivative was silently lost. Exact repair: get autograd.grad(objective, active_leaves+parameters, allow_unused=True) once, seed gradients with direct parameter derivatives, then add replay scene VJPs. These direct and replay paths are disjoint because scene leaves were detached. Root's reread contains this repair.

### Additional concrete defects sent to root

5. **Panel-width mismatch.** At native_amplitude_operation.py `genes=scenes[0].gene_ids`, validate `len(genes)==self.base.n_genes` before chunking. The first-read implementation only compares gene IDs between scenes. A three-gene fitting panel with a two-gene base silently fits the first two and stores three state.gene_ids; full query returns two columns and a query for the third gene indexes beyond the returned tensor. This is an API correctness error, not a general panel-reordering concern. Reject the mismatch before any forward/calibration.

6. **Replay checks omit squared_target.** In amplitude_calibration.py the first pass stores all five statistics, but replay compares only squared_shape, target_shape, basis and log_amplitude. With two equal-q cells, y=(1,3) and y=(2,2) have identical target_shape but different squared_target. A stateful callback may switch between them without rejection, returning a stale objective (the derivative may still coincide). Exact repair: compare stat.squared_target against rows[d][2] as well, while continuing to apply VJPs only to the four differentiable outputs. No extra y gradient is needed.

7. **Absolute PSD tolerance admits a negative penalty at small scale.** A builder returning 1e-20*[[1,-2],[-2,1]] passes either the initial absolute -1e-12 threshold or the reread `64*eps*max(1,maxabs(metric))`. With data Gram=1e-22*ones, Q has positive diagonals but negative curvature along the feasible nonnegative direction (1,1); coordinate_solve runs, so its positive-diagonal check does not repair the false PSD promise. Exact repair: treat the zero matrix separately and use a relative eigenvalue tolerance scaled by the metric's actual nonzero norm and dimension, without max(1,...). Validate nonnegative s before treating a caller-supplied sufficient-statistic Gram as PSD. A stricter alternative is a custom factor F interface defining K=F^TF, which guarantees PSD structurally. Built-in identity/diagonal/full Gram choices do not exhibit this specific malicious/invalid-builder problem.

The last hash capture was amplitude_calibration.py `BE86C8571240F96A1E476E726AAE656D9CAE1D548EF51D47B3E83051A1E04D58`, native_amplitude_operation.py `4E92F356F31DCBBCCAE4991A058A88ED16E6C3EBF3EEB436E9F4FE346D34ABCF`, test_amplitude_calibration.py `5B4EAD0DBBAC784AF1BDF301BFC1AA37ADD7A8A60102705A5884A7C41C53BE82`. Files were live-edited by root; these hashes identify the capture, not a tested/frozen release. Items 5-7 were reported against the named functions before further root repair and require root's final verification.

Final targeted reread observed root's repairs for items 5-7: panel-width check at native_amplitude_operation.py:115; nonnegative sufficient-statistic admission at amplitude_calibration.py:150; relative PSD tolerance `64*p*eps*maxabs(metric)` at line 177; and squared_target replay equality at line 232. All seven specific defects now have observed source repairs. No remaining defect from this review is asserted against that reread. Root's behavioral checks, not this read-only inspection, establish execution evidence. The earlier hashes deliberately remain labeled captures rather than hashes of the subsequent repaired state.

## Finite fitting and saved-only persistence review, 2026-10-30

Parent next authorized review of `NativeAmplitudeOperation.fit_finite` and `native_amplitude_persistence.py`. Only this report pair was edited. No source, tests, data or weights were changed or executed. Root's actual descriptor and fresh-subprocess checks supply their own execution evidence; the findings here come from the operative source.

### Exact transaction and finite-learning findings

**F1, observed repaired during review:** the initial fit_finite trial handler caught only TimeoutError and FloatingPointError. A ValueError from an amplitude loading admission or sufficient-statistic finite check after apply_profile_direction escaped with trial parameters still installed, invalidating the last accepted state. Root added `except BaseException: self.load_state_dict(snapshot); raise`, which restores the tensor transaction before propagating unexpected failures. Normal rejected/backtracked/expired trials already restore the accepted snapshot before the next attempt or return. Root also added a fixed supervision hash before/after every full evaluation. Deadline checks before and after evaluation prevent accepting a result completed past the deadline; an expired first evaluation raises without fabricating an accepted state. `STALLED_NOT_CONVERGENCE` correctly avoids a convergence claim.

**F2, remaining at first review capture:** the new supervision hash covers counts, masks and group/gene/native IDs, but excludes operative evidence values, validity, geometry/graph and scaler. Thus an H tensor changed between whole evaluations can alter the objective without changing this hash; each individual replay may still be internally consistent, so its equality checks do not catch the inter-evaluation change. Compare the accepted old-H objective to the proposed new-H objective and a false decrease can be accepted. Exact repair: bind the finite fitting input identity before initialization/evaluation, including the actual fixed H inputs/geometry/recipe plus scaler content, and check it before/after every evaluation. Reuse an existing complete evidence fingerprint if available; do not substitute supervision identity for full objective identity.

**F3, explicit budget fields silently ignored:** fit_finite accepts ProfileSchedule but does not use max_statistic_values or max_profile_tape_values, unlike the historical profile consumer. With basis_count=2, gene_chunk=1 and either declared cap=1, it still constructs a four-element gene Gram. Exact repair: enforce the applicable new sufficient-statistic/replay storage bounds before block/evaluation construction, or expose a distinct finite schedule that explicitly rejects/does not promise the unsupported historical caps. The before/after max_seconds check does not enforce those memory bounds. This is a specific schedule API mismatch, not a scientific-performance conclusion.

The physical initialization/gradient units in the actual source are consistent: coefficient mode uses the fitting-only native observed-count mean repeated across simplex-basis coefficients, stores the actual fixed c0, restarts the same c0 at every evaluation, uses lambda_c/P and retains all finite-J derivatives. Prediction-energy/diagonal modes use a separately declared dimensionless penalty and exact zero c0. The .01 proper-tail factor appears once in the parameter update. No coordinate-scale-covariance claim should be transferred from zero-c0 energy modes to the fixed nonzero physical c0 mode.

### Exact persistence and lineage findings

**P1, source binding occurs too late:** SavedAmplitudePredictor.__init__ obtains fresh source_pins() rather than inheriting the source identity of the operation/evaluation that produced state. If source files change after calibration but before wrapper construction, the wrapper labels an old in-memory computation with new source bytes and save accepts that new pin. Checking only changes after wrapper creation leaves this window. Exact repair: bind source identity when the operation/finite evaluation is created, check it through fitting/calibration, retain it in the resulting state/receipt, and require wrapper/save to use that inherited identity. Current loader comparison to current source is useful but cannot repair a falsely rebound provenance record.

**P2, bypass/eligibility consistency is not validated:** validate_state checks shapes and finiteness but not the semantic relationship between eligibility_weights and bypass. A one-eligible-gene state with bypass replaced by false remains admissible and query incorrectly activates the ell path; this is the exact single-eligible query failure above, now through the saved-state API. Exact repair: require nonnegative normalized weights on the declared fitting scene rows; derive expected bypass as `(weights>0).sum(0)<2`; require bypass equality and zero k on bypassed genes. Also enforce the declared mode's c0 contract (energy modes zero), finite positive ridge and integer positive sweeps when accepting a persisted state. None requires refitting or query outcomes.

**P3, hashed operative scalars are not necessarily serialized:** parameter_identity now correctly includes public numerical attributes in addition to config and buffers, while save serializes only base.config and the amplitude constructor options. A legal direct recalibration after `base.gain_bound += .01` produces a self-consistent terminal state; save validates and publishes it, but load reconstructs the old gain_bound from config, then fails its own identity check. Exact repair: either require operative scalar attributes to match the serialized reconstruction configuration BEFORE save publication, or serialize and restore the explicit operative scalar map. Do not remove those fields from prediction identity. The example uses the provided direct calibration API and does not rely on editing private flags or forging an initializer.

The saved-only guard is correct on the ordinary load path reviewed: load constructs via __new__, installs terminal tensors without forging a clean initializer receipt, sets `_prediction_only=True`, and fit_finite rejects it before fitting. Constructing a new NativeAmplitudeOperation from its loaded base also lacks the required initializer-created binding. No normal serialization route bypass was identified. Mutating private flags/forging public Python objects is not evidence of a routine schema bypass. Excluding initialization_seed from the numerical prediction stamp is reasonable because it is provenance, not a query input; it must remain in the separate initialization lineage. The persistent source and receipt identity still need the explicit P1 binding above.

F2/F3/P1/P2/P3 were sent to root as concrete findings with repairs. This is a live-source review, not a frozen certification. Root owns the final integration and behavioral verification.

### Live repair follow-up

A later reread observed inherited import/operation/evaluation source pins; declared statistic/tape cap checks; fixed H object/tensor-version checks before and after each evaluation; saved eligibility/bypass and mode/c0 consistency checks; and operative runtime-scalar persistence. These address the concrete F2/F3/P1/P2/P3 mechanisms above at the level of ordinary immutable PyTorch input objects. The tensor-version sentinel is an object/version contract, not a cryptographic byte claim about arbitrary external NumPy or raw-memory writes. Root owns its behavioral verification.

**P4, new loader guard bypass introduced by unrestricted scalar restoration:** the new loader restores every supplied numeric_state key satisfying only hasattr and scalar type. An otherwise unchanged valid payload can add `numeric_state['']['_prediction_only']=False` and `numeric_state['']['initial_parameter_identity']=calibration['parameter_identity']`. Both fields exist at restoration time, both are excluded from parameter_identity, and both setters succeed. Validation still accepts the terminal state, but fit_finite now passes both its saved-only flag check and fresh-initial-identity check. This is a concrete serialized-data route around the advertised fresh-fitting guard, not arbitrary method monkeypatching. Exact repair: enforce the path/key whitelist produced by runtime_scalars on the newly constructed operation, rejecting private and provenance/guard keys, and set `_prediction_only=True` unconditionally AFTER scalar restoration. The loaded base still lacks a clean initializer binding, but fit_finite does not call base.validate_fit_initialization again, so that does not stop this route.

**F4, avoid accumulating unused detached Grams across blocks:** calibration_and_gradient's `results.append(result)` retains every result.gram_data, result.metric and result.amplitude through the entire panel, although its consumer uses only coefficients/log_rms/bypass/objective. The new admission estimate is per block. With G=100, P=2 and gene_chunk=1, a per-block statistic cap of four passes while results accumulates two 100x2x2 Gram collections plus Dx100 amplitudes. Exact repair: retain only the four consumed fields per block (or write the small coefficient/RMS state to an explicitly budgeted destination), allowing Gram/metric/amplitude to be freed before the next block. State clearly whether a cap concerns per-block work or whole-call peak; no measured-peak claim is made here.

Final targeted reread observed both follow-up repairs: persistence computes the runtime_scalars whitelist on the newly constructed operation and requires exact module-path/key sets before restoration, then unconditionally reasserts `_prediction_only=True` afterwards; calibration_and_gradient retains only `(coefficients, log_rms, bypass, objective)` per block. Thus the concrete P4 payload route is rejected before setattr, and F4's accumulated unused Gram/metric/amplitude retention is removed. No remaining source defect from this scoped review is asserted after that reread. This statement concerns the described mechanisms and ordinary immutable-object contract; root's final tests establish behavior, and none of this is an efficacy or production-readiness conclusion.

## New graph operation, loader and shared protocol review

Scope: read-only review of native_graph_operation.py/native_graph_persistence.py, the four shared hooks in native_amplitude_operation.py and dynamic common-validation hook in native_amplitude_persistence.py. No graph fitting, material reading, tests, source edits or science execution by this reviewer. Parent reported a preceding original14 A-CAL invented joint; that historical receipt is not used here as verification of these new graph/hook source bytes.

The raw-f bridge computes s_g=sum W f_g^2, t_g=sum W f_g y_g, with constant basis=1 and ell=0. Thus no normalization discards raw amplitude. P=1 coefficient prior uses lambda_c with coefficient units count per raw-response unit; its fitting mean is explicitly labeled a fixed numeric initializer, without asserting a homogeneous-count identity. In exact arithmetic J>=1 yields c_g=max(0,t_g/(s_g+lambda_c)); subsequent sweeps leave this value unchanged. The implementation still differentiates the actual finite trajectory and float arithmetic rather than substituting an envelope. In the positive scalar branch the analytic derivative is dL=.5*c^2 ds-c dt, which is a useful named joint for root's check, not a claim that I ran it. Constant basis/ell do not drop the f path through s/t. New whole-model construction installs original14 only through the explicit production factory, casts encoder32/context64, checks original initial tail and binds the full graph weight/config state. Distinct graph schema plus saved-only object construction prevents routine cross-schema load or fresh-fit reuse.

### G1: fresh full-model scalar ancestry gap

At first read _validate_initialization checked _model_fingerprint(base), covering config and state_dict but not operative numerical attributes. `prepare_graph_fixture(...); base.eta_bound += .01; NativeGraphOperation(base,...)` passed the fresh-model check while changing the operative response envelope. The operation then took its initial_parameter_identity from the modified model. Exact repair: record runtime_scalars(base) in the initializer-created receipt and compare it at fresh-operation admission. A later reread observed this operative_scalars record and comparison in both fresh validator and saved ancestry validator. This closes the described gap without treating arbitrary changed bounds as the original fresh model.

### G2: graph save could publish a state its loader cannot reconstruct

Graph save recorded numeric_state but loader required exact equality to constructor scalars; unlike A-CAL it did not restore a map. A direct recalibration after runtime-bound modification could pass tensor/state checks and publish a file, then fail reload against old base.config. Root's new saved validator also compares current runtime_scalars(base) to the immutable initialization operative_scalars record, rejecting this drift before save publication. For this graph learner, keeping bounds fixed to the constructor/initial lineage is a coherent repair; no unrequested dynamic-bound learning is implied.

### G3: common validation hook half-accepts the wrong wrapper family

After common validate_state dispatches to operation._operation_source_pins(), SavedAmplitudePredictor(graph_operation, graph_state, scaler, receipt) can pass its constructor and delegate prediction, yet save then accesses absent operation.amplitude/head_seed and raises AttributeError. The subclass relation means an isinstance(NativeAmplitudeOperation) check alone is insufficient. Exact repair: keep the shared common validator available to graph, but require the A-CAL wrapper's actual amplitude/contextual protocol at its own constructor, while SavedGraphPredictor retains its graph guard. This is a narrow new shared-hook API issue; it does not require rejecting graph in the shared validation helper.

### G4: mixed imported shared-kernel source seal

At first read graph.operation_source_pins() started with amplitude_source_pins(), which reads current disk bytes. If amplitude operation is imported, its source changes, and then graph operation is imported in that process, graph captures new disk bytes while inheriting the old in-memory NativeAmplitudeOperation class. Its own union-to-current comparison passes. Exact repair: additionally compare the imported amplitude module's original import pin snapshot with current amplitude source pins before minting the graph union/factory identity; inherit the loaded module's identity rather than silently rebinding it. Fresh-process checks normally avoid this specific window and therefore do not establish that the mixed-import guard exists.

G3/G4 were sent to root as concrete pending repairs at this capture; G1/G2 repairs were observed in the live reread. Root owns final targeted execution and source-freeze identity. This review asserts no efficacy or scientific maturity.

Final scoped reread closes G3 and G4: SavedAmplitudePredictor.__init__ locally imports NativeContextModel and requires both that actual base family and SharedLogAmplitude, rejecting the graph subclass before common validation/save. graph.operation_source_pins compares current amplitude_source_pins with the inherited module's _AMPLITUDE_EXECUTION_PINS before extending the union. My additional NameError comment was a false finding: I checked the top-level imports without accounting for the valid function-local import. The precise reread shows that import immediately before the guard; no import repair is established or required. This correction is separate from the real G1-G4 findings. All four graph/shared-hook findings have an observed repair; no further source defect is asserted by this scoped reread. Parent separately reports graph original14 execution at its own immutable pre-guard pinset; subsequent descriptor regression supplies its own evidence, and this report does not transfer either execution result across source versions.

## Frozen training targets and cross-fitted compressed-H teacher review

Scope: new training_targets.py/crossfit_teacher.py, optional training-provider seams in A-CAL/graph and v2 saved provenance. No source/test edits, input/material reading or execution by this reviewer. The positive teacher is explicitly the compressed-H biased baseline. This section does not resurrect the withdrawn residual bridge, claim noise-unbiasedness, or infer scientific maturity.

Concrete exclusion and target checks in the read source are coherent: every teacher training row excludes all scenes of its held-out group; complementary gene indices exclude the whole target block before log1p or mask transformations; target genes are used only as output labels on other groups. Held-group complementary RNA is a training-only teacher input, not a student query input. Own target-block Y appears in the explicit `(1-alpha)Y` blend, which is intentional and must not be mistaken for a teacher-leakage failure. Alpha zero returns RawTrainingTargets before consulting features, gene_blocks, teacher schedule or fit-group configuration. FrozenTrainingTargets binds ordered scene/gene/native IDs, original count/mask bytes and explicit target space; returns owned detached copies; preserves missing zero storage; and never replaces scene.counts. Feature tensors are owned CPU float64 copies and have their scene/group/gene/row identity and content checked. These statements concern the cooperative declared image-only-feature contract; arbitrary false ancestry declarations are not validated by the mathematics.

Teacher numerical fitting constructs fixed row covariates/labels, uses equal-group masked original-unit risk, retains all ordinary parameter gradients, and restores accepted teacher state on expected Exception failure before returning TeacherFitError. No failed factory returns a partial Z. A non-increasing finite risk step is the declared acceptance rule, not a convergence claim. Student coefficient initialization, CD sufficient statistics and outer acceptance all read the same frozen Z; signed Z is admitted only through explicit signed_surrogate provenance while raw scenes retain their original nonnegative integer-valued counts. The actual v2 payload contains compact JSON provenance and model/calibration tensors rather than provider objects, teacher models or training target arrays; query does not call the training provider. Three new concrete seams were reported below.

### T1: unbudgeted post-fit diagnostics after expiration

The newly added raw/target diagnostics execute a complete H-only prediction for every fitting scene after the finite optimizer has stopped, including status TIMEOUT_LAST_ACCEPTED. They have no deadline check, so a timeout can still trigger the most expensive full-panel passes; any diagnostic error also prevents returning the already accepted state. Exact repair: make these explicit budgeted optional work, skip with diagnostics_status=SKIPPED_DEADLINE when expired, and record diagnostic failure without discarding or refitting the accepted terminal transaction. Check the deadline before expensive provider validation when entering an already-expired evaluation. Distinguish diagnostic completion from learner acceptance in receipts.

### T2: teacher-generated Z lacks inherited executed-source identity

The new teacher metadata records schedule, feature/data/target hashes, fits and trials, but does not bind the code that executed the teacher factory. Student execution pins come from the student's import time. Concrete window: import old crossfit_teacher, change its file, then import the student operation and invoke the old teacher function; the provider has no teacher execution pin to distinguish old in-memory teacher code from the newly pinned disk bytes. Exact repair: capture the teacher/training-target module's source identity at module import, check it before/after generation, and inherit it into frozen provider provenance. Student/saved metadata should carry this identity, rather than minting a new teacher execution identity at student creation. This concerns only the new target-generation chain; no broader source audit is implied.

### T3: sliced provider API ignored by the statistics hooks

Both statistics implementations call `_training_target(scene)[:, first:last]`. The nonraw hook invokes provider.target(scene) without the supported slice, cloning full NxG Z before slicing. With gene_chunk=1 it still allocates NxG targets on every scene visit/replay and repeats whole-panel target copies across G gene blocks. Exact repair: add first/last to _training_target, use provider.target(scene,first,last), validate against the corresponding native/gene count-mask slice, and call that sliced hook directly from each statistics method. Full Z reads remain explicit for whole-objective identity and initialization. This is a concrete new target-copy/block-memory seam, not a request for additional experiments.

T1-T3 were sent to root with repairs. No target-block or held-group exclusion flaw was identified in the concrete teacher loops reviewed. Parent's invented checks and subsequent source changes have their own evidence identity.

### Targeted T1-T3 repair reread

T1 is repaired in the inspected source: optional diagnostics are gated before the phase and before/after each scene query, expired/partial diagnostics retain None metrics and SKIPPED_DEADLINE, failures record FAILED_<type> without discarding the accepted fit, and actual attempted H-only query visits are counted. This is a scene-boundary deadline contract, not preemption inside an already running scene forward.

T2 is repaired for the reported teacher-generation identity window: training_targets captures its import-time file pin and validates it; crossfit_teacher inherits that target-module pin, captures its own import identity and checks it around positive generation. Frozen provider provenance retains provider execution pins and positive teacher metadata retains teacher execution pins. The v2 saved-state validator checks these inherited records against the actual student execution source union. Alpha zero remains before positive teacher validation, feature/gene-block/schedule/fold configuration, preserving its raw branch.

T3 is repaired: _training_target now accepts first/last, passes them to provider.target and validates the matching raw-count/mask slice. Both A-CAL and graph statistics invoke the sliced hook directly. Full-target accesses are explicit at initialization or whole-target identity/diagnostic seams rather than hidden per gene block.

The newly supplied features_from_fresh_student helper was read only for its stated scope: it checks a fresh student stamp/image-only-or-fresh initial binding and exact outer H/scaler membership, calls the actual encoder on scene.evidence, and gathers detached context fields without reading counts/observed. Its provenance explicitly includes inner-held H in outer-fitting H-only preprocessing and labels H0 compressed, without full-H sufficiency. Parent reports a NoRNAInput poison test and five invented integrated tests; those are parent-owned execution evidence, not tests run by this reviewer. Signed-target source support does not instantiate the withdrawn/default residual bridge.

All T1-T3 concrete findings are closed on this targeted source reread. No broader audit was performed and no scientific maturity, real-data benefit, or cross-version execution equivalence is asserted.
