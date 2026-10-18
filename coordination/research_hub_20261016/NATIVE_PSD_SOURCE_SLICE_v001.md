# Native quadratic mean projection: implementation slice

2026-10-18 / D240, continuing direct user D234 and D239. Sole repository
C:/Users/fsy/Desktop/VirtualST_Methods; root V012 alone owns canonical/index/Git,
actual IO/runner/checker/card/server. Final scientific mainline remains unfrozen.

## Accepted construction and ownership

Implement fusion_next_construction_v002.md (SHA256
4cf57552fb7a2d1b871f479df0787e587ceceea9b198700039bc7a50b8d5a2eb).
This is a NEW positive-quadratic native-mean estimator and profiled training
algorithm. All old source/cards/results remain unchanged, including D238 failure.
No latent/joint auxiliary enters this new mean objective. C is positive bounded
count-density retrieval, not a residual teacher or calibrated reliability gate.

Existing METHODV014 owns ONLY src/virtualst/native_psd_v001/,
tests/native_psd_v001/, knowledge/method_construction_20261016/native_psd_v001/,
work/method_construction_20261016/native_psd_v001/, EXCEPT root-owned
src/virtualst/native_psd_v001/psd_solver.py and
tests/native_psd_v001/test_psd_solver.py. Treat root core completion_v002 as an
immutable dependency. A necessary repair goes to root; do not edit these files.
No other source, old output, canonical file, common index, Git or server writes.

Root numerical source supports a compact symmetric operator; do not materialize
resident G*N*d*d features or J*G*d autograd graphs. Root owns real integration.
Implementation and essential constructed checks only; no original RNA/pixels/H
feature cache/weights, actual model fitting, CUDA or server activity in this slice.

## Required concrete interfaces

Reuse canonical virtualst.fused_native_v001.contracts.AtomicCase and the immutable
ReferenceBank when useful. The latter stores normalized density-minus-one values;
recover nonnegative density ratios only inside allowed views, using value_mask.
Every own-patient exclusion must use its wholly excluded scale/values, not only
mask keys. Fixed raw-H cosine keys, beta=sqrt(hidden); v=sqrt(r/(1+r)). Cache v
only for an exact boundary/panel/basis/exclusion; it is independent of theta/Q.

Provide an INTERFACES_v001.md with signatures before root runner integration.
Normative source API (minor naming refinements must be explicitly reported):

- NativePSDModel(input_dim,gene_ids,hidden=32,seed=20261017,
  epsilon_m=1e-8,reference_enabled=True,dtype=torch.float64). Small affine theta,
  phi=[1;tanh(theta*h+b)/sqrt(hidden)], persisted full symmetric Q per gene.
  Positive atomic mean epsilon_m+z^TQz; native prediction is W times that mean.
  Reference off bypasses bank access entirely and removes every reference term.
  Model expected_feature_identity binds the common H basis, not a case hash.
- predict_mean(case,bank=None,reference_enabled=True) returns native [N,G],
  without target/posterior/optimizer reads. Persisted reference flag is ANDed with
  caller flag. Tiny negative floating-point quadratic roundoff may be handled
  only by a declared tolerance; reject materially non-PSD/nonfinite states.
- NativeMoments / compact operator: shape=(G,Nrows,k,k), dtype/device,
  validate(), predict(Q)->[G,Nrows], adjoint(R)->[G,k,k],
  frobenius_squared()->[G,Nrows]. Store common C_i and only t_ig,u_ig for reference.
  For on rows ||S||F²=||C||F²+2||t||²+u²; off rows omit t,u. `validate` checks
  immutable small state at controlled boundaries, not every head iteration.
- PSDControl(rho=1e-3,c_trace=.1,nu=1e-3,reference_on_weight=.8,
  epsilon_anchor=.01,epsilon_rank=1e-6). Frozen finite JSON-compatible values;
  positive rho. Main proposed menu rho in {.001,.01}, other constants fixed.
- fit_model(cases,gene_ids,control,*,solver='profile',reference_enabled=True,
  model_kwargs=None,max_steps=128,outer_steps=4,head_steps=512,seconds=43.,
  head_seconds=8.,lr=.003,seed=20261017) -> FitResult(model,bank,report).
  `factor_bp` is the same quadratic forward family with square full-rank B,
  Q=B B^T, joint updates of B/theta and penalties evaluated on Q. It uses the
  SAME efficient moments/cotangent, never a deliberately slower atomic control.
  Root will freeze actual finite runtime values after the invented-shape check.
- save_h_only(model,bank,directory,ancestry=...) and
  load_h_only(directory,device='cpu',dtype=None)->(model,bank,metadata).
  Exclusive bounded JSON+NPZ, no pickle/q/optimizer/training targets/callbacks.
  Reuse inspected safe NPZ utilities if suitable; exact schema/source/config,
  Q PSD/dimensions/finite values, bank identity/dtypes, panel/basis, flags and
  archive/header limits must precede deployment construction. Arbitrary metadata
  never executes code. New-input H-only save/reload agreement is required.

## Objective and updates

Follow construction sections4-6 literally. Original observation count n_p excludes
the extra on/off risk view. Weights a_igr=G*pi_r/(P*n_p); QP targets are
Y-epsilon_m*row_mass, possibly negative because of the declared offset. The
original Y remains observed nonnegative integer counts. Direct uses off weight1;
reference uses deterministic .8 on/.2 off. This is a working-risk mixture,
not additional independent RNA measurements or a likelihood duplication.

Q0_g=q_g e0e0T uses fit-only patient-equal Y/row_mass means. T_g is
.1*rho*(q_g+.01)*diag(0,1,...,1[,1]); do not shrink the intercept with tau I or
replace Q-anchored ridge by factor shrinkage. Common initialization is
Q0+1e-6*(q_g+.01)*I, including for full-rank factor BP. theta0/seed are matched.

Root solve_psd returns SUM-gene objective/gap; pass normalizer=G so its tolerance
uses the mean-gene gap and initial mean objective. Profiled J=Fsum/G+theta prior.
Source defaults atol1e-8/rtol1e-5, finite head budget and latest saved head bound.
Use the exact compact native cotangent from section6, checked against autograd.
No dQ/dtheta is needed for the exact penalized VALUE at a unique head solution;
approximate heads retain their actual certificate and derivative qualification.

Profile outer descent: propose eta1 with <=6 halvings, c_A=1e-4, at most one
prebudgeted old-head refinement. Recompile/re-solve every candidate and charge it.
Accept only U_new <= (U_old-Delta_old)-c_A*eta*||g||², where Delta_old is the actual
saved mean head bound. Otherwise report head-limited or line-search stall without
claiming convergence. The bound concerns the penalized mixture value; it is not
an unpenalized/held-risk guarantee. A zero head gap is not an outer optimum.

Every expensive forward/solve and full candidate verification stays within the
one fit budget. After a candidate objective, reread clock before atomic commit.
Expired proposals restore theta/Q and all optimizer/training state; costs stay
charged. Report latest complete on/off/mixture MSE and objective/certificate,
whose state and reference mode are explicit. Unknown diagnostics remain unknown;
no fresh expensive post-deadline pass.

## Accounting, checks and root experiment boundary

Report actual model/bank constructions, original supplied case/patient/panel IDs,
reference cache/moment/adapter passes, all head solves (initial/trial/refinement),
head attempted iterations/spectral proposals/commits/restarts and gap statuses,
outer attempted/accepted trials, factor-BP Adam attempted/executed/committed,
measured times and limits. Solver work is optimization work even with no Adam.
Model reloads are constructors, not new fits. No scientific utility is inferred.

Only necessary NEW constructed checks: Wm=trace moments with unequal/overlap/masks;
exact bank-off/whole-patient exclusion; tiny convex head vs independent solution
and bound; native cotangent vs autograd/finite difference including PSD boundary;
same-pool/different-covariance teacher and losing regime; deadline transaction;
bounded persistence/new-H reload. Preserve failures. Do not replay old suites.
One real-shaped invented case should measure actual compilation/solve/persistence
costs before root selects a finite card. Target one CPU thread and modest memory;
no installs or full old experiment. Charge every constructed optimization call.

Root plans the smallest complete four-arm actual comparison: frozen softplus
direct primary reference, PSD direct/profile, PSD reference/profile (candidate),
same-forward PSD reference/factor-BP. Two controls/four LOPO+final imply36 fits
if complete, not4. Root may reuse byte-pinned H-only final-token caches from the
closed run with explicit parent preprocessing cost and adaptive-data disclosure.
This is not actual release: root still owns final source acceptance, independent
literal roundtrip, new exact source/card/support/output and one finite invocation.
All16 H-only predictions must precede four once-only held-RNA reads. No final
mainline, independent confirmation, physical fine truth or distributional claim.
