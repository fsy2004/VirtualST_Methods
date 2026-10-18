# Native PSD v001 concrete interfaces

2026-10-18 / D240 / METHOD V014. Sole repository VirtualST_Methods; root V012
owns canonical/Git/actual IO/runner/checker/card/server. Root psd_solver.py and
test_psd_solver.py are immutable dependencies pinned by core completion_v002.
All fused_native_v001 files/results remain unchanged. Constructed inputs only.

## Canonical cases, bank and fixed reference

Reuse virtualst.fused_native_v001.contracts.AtomicCase/validate_cases and
virtualst.fused_native_v001.reference.ReferenceBank without modifying them.
Native count/missingness/patient/measurement/support contracts are unchanged.

reference.py exposes `reference_values(case,bank,gene_ids,hidden,*,enabled=True,
dtype=None,device=None,gene_chunk=32)` -> detached Tensor[J,G], bounded in [0,1].
Before any bank access, enabled=False or bank=None returns zeros. Use the whole
patient-excluded BankView and its own scale/values; raw-H cosine keys with
beta=sqrt(hidden), masked ratios=(1+view.values)>=0, then sqrt(r/(1+r)). No
learned projection, query RNA or theta/Q dependence. A fit caches these values
only within its exact immutable case/bank/panel/basis/exclusion boundary.

## Model and compact moments

model.py: `NativePSDModel(input_dim,gene_ids,hidden=32,seed=20261017,
epsilon_m=1e-8,reference_enabled=True,dtype=torch.float64)`.
`adapter` is nn.Linear(input_dim,hidden); `encode(case)` returns
phi=[1,tanh(adapter(H))/sqrt(hidden)] with its adapter gradient preserved.
`Q` is a persisted symmetric PSD buffer[G,k,k], k=hidden+1+int(reference_enabled).
`set_Q(Q)` validates finite shape/device/dtype/symmetry/PSD. `config()` returns
exact constructor JSON arguments. `expected_feature_identity` is a required
declared common basis for export. `fit_metadata` is bounded JSON finite-fit status,
selected control and latest head certificate/diagnostics; no trainer state.
`predict_mean(case,bank=None,*,reference_enabled=True)` -> [N,G], epsilon_m*mass
plus moment contraction. Saved reference flag AND call flag precedes bank access.
Reference-capable models retain the final coordinate at zero when off; that
fallback differs from a separately fitted direct model. Tiny quadratic roundoff
uses a fixed declared tolerance; material non-PSD/nonfinite states are rejected.

moments.py: `compile_moments(case,phi,v=None,*,gene_count,
reference_enabled=False,gene_chunk=32,edge_chunk=256)` -> NativeMoments.
reference_enabled declares the extra coordinate/dimension; v=None yields its
exact zero/off moments. NativeMoments stores detached C[N,p,p] and, for reference
dimension, t[N,G,p],u[N,G]; no resident G*N*k*k. Constructor
`NativeMoments(C,t=None,u=None,*,gene_count,reference_enabled=False)`;
`concatenate_moments(sequence)` concatenates native rows/modes, preserving G/k.
Protocol: shape=(G,N,k,k), dtype/device, validate(), predict(Q)->[G,N],
adjoint(R[G,N])->[G,k,k], frobenius_squared()->[G,N]. Validation at controlled
construction/head boundaries, not repeated per iteration.
`native_cotangent(case,phi,v,Q,coefficients,*,gene_chunk=32,edge_chunk=256)` ->
d/dphi sum_ig coefficients[N,G]*mu_ig. Coefficients already include a*error/G;
the function adds no normalization. Q dimension determines the reference slot;
v=None removes its cross term. Backpropagate this J*p cotangent through encode.

## Fitting and accounting

training.py: frozen `PSDControl(rho=1e-3,c_trace=.1,nu=1e-3,
reference_on_weight=.8,epsilon_anchor=.01,epsilon_rank=1e-6)`.
`fit_model(cases,gene_ids,control,*,solver='profile',reference_enabled=True,
model_kwargs=None,max_steps=128,outer_steps=4,head_steps=512,seconds=43.,
head_seconds=8.,lr=.003,seed=20261017)` -> FitResult(model,bank,report).
Root owns patient-grouped panel selection/LOPO and final refits; every call here
is one actual fitting attempt and builds one model/bank. No hidden inner CV.

Original n_p pools observed entries per patient BEFORE mode duplication.
a_igr=G*pi_r/(P*n_p), ytilde=Y-epsilon_m*mass. Reference mixture .8on/.2off;
direct only off. q_g is exact fitting-only patient-equal density mean (not the
reference scale floor); Q0=q_g*e0e0T, T=.1*rho*(q_g+.01)*diag(0,1,...,1).
Common Qinit=Q0+epsilon_rank*(q_g+epsilon_anchor)*I and theta0 match both solvers.
Head calls pass normalizer=G, penalty=T, positive rho, atol1e-8/rtol1e-5.
Profile value includes theta prior nu/(2*n_theta)||theta-theta0||^2. Envelope
partial gradients retain their actual approximate-head gap qualification.
Outer eta1, <=6 halving trials, c_A1e-4, at most one prebudgeted old-head refinement;
accept only U_new <= U_old-Delta_old-c_A*eta*||g||^2. No outer optimum claim.
factor_bp uses full square B with Q=B B^T, same compact operator/cotangent and
Q-based regularizers; AdamW weight_decay=0. Full-rank B matches Qinit exactly.

Report the exact common names from NATIVE_PSD_OUTPUTS_v001.md: status, failure,
latest_finite_state (alias latest_complete_state), elapsed_seconds, seconds_limit,
model_constructions, bank_constructions, posterior_count=0, case/patient/gene
identities; reference_cache_builds, moment_compilations, adapter_forwards;
every head solve/report and total head attempted iterations/spectral proposals/
commits/restarts; outer_attempts/outer_accepted. optimizer_attempts/executed/
committed denote Adam ONLY (profile constructs/calls no Adam). One adapter
forward is one AtomicCase encode; one moment compilation is one case/mode
compile_moments; one reference cache build is one case reference_values call.
Any batching refinement is reported before final acceptance. Convex head/spectral
work is always separate from Adam. Measured limits and saved history are retained.
optimizer_attempts increments immediately before Adam.step; transaction starts
including pre-step gradient work are separately reported. Adam moments must be
finite after the step and again before commit; nonfinite states roll back even
when parameters and forward predictions remain finite.
last_diagnostics uses on_native_raw_mse, off_native_raw_mse,
mixture_native_raw_mse, objective, mean_head_gap (head_gap alias), head_status,
head_gap_status, min_eigenvalue and state_provenance. A direct arm's on risk is
explicitly None. Factor BP has no convex-head gap certificate and reports None.
Profile head_spectral_setup_calls additionally counts four source-derived batched
spectral calls per returned root solve; failed partial core work is marked unknown.
last_diagnostics binds objective, on/off/mixture raw MSE, head gap/certificate to
the saved state. Read clock after candidate verification before atomic commit;
rollback theta/Q/B/optimizer on expiry. Costs are never rolled back and expired
diagnostics stay unknown. No new expensive post-deadline forward.

## Deployment persistence

persistence.py: `save_h_only(model,bank,directory,*,ancestry=None)` -> metadata;
`load_h_only(directory,*,device='cpu',dtype=None)` -> (model,bank,metadata).
Exclusive NEW metadata.json+state.npz, bounded NPZ_STORED, numeric arrays only,
strict exact source/config/basis/panel/support/flags/bank identities, Q PSD/finite
checks BEFORE deployment construction. Original bank dtypes are preserved;
optional model cast never rewrites bank identity. Loaded model enters eval.
No targets, q, optimizer, arbitrary callbacks or serialized trainer continuation.
Training anchors/theta0/history stay in fitting receipts. New H prediction must
agree after reload; no scientific result follows from constructed checks.
Concrete schema is virtualst.native_psd.h_only.v001. Numeric model state names
are Q, adapter.weight and adapter.bias; top-level metadata contains schema,
config/config_sha256, bank, flags, expected_feature_identity, fit_metadata,
conventions, source_pins, ancestry, arrays and archive. flags.reference_enabled
must equal config.reference_enabled. source_pins is a sorted fixed 13-file list:
seven native PSD files, the five inspected old parser dependencies and the
virtualst package initializer. Source/config integrity is not an authenticity
signature. The immutable old ZIP/NPY parser utilities are reused without edits.
Limits: metadata2MiB/archive256MiB/members256/NPYheader16KiB/total32M tensor
elements; D8192/G4096/hidden256 upper bounds subject to tighter total limits;
bank64patients/20M excluded-transform elements. Q PSD/symmetry is checked on
numeric payloads before Torch construction, with per-gene relative roundoff
1e-10 float64/1e-5 float32 times max(1,maxabs eigenvalue). No rank truncation.
