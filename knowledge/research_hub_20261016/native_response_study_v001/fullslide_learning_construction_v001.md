# Whole-slide learning for native tissue-response inversion

Status: COMPLETE MATHEMATICAL/RESOURCE CONSTRUCTION; UNIMPLEMENTED, UNEXECUTED,
UNMEASURED. 2026-10-19, D280, sole repository VirtualST_Methods. The companion JSON
pins inspected inputs and identifies the next NEW source frontier. This record
matures HANDOFF_N3 lines 40-42; it does not modify responsev001/v002 or their evidence.
Requested critical reasoning route: gpt-6-astra/ultra, no fallback. Dispatch is
configuration evidence, not independent hidden-runtime attestation. Root owns
source execution, canonical records, indices and Git. This worker wrote only this
MD and its JSON; no imports, tests, fits, data, weights, WSI, CUDA or server access.

## 1. Useful change, source facts and scientific interpretation

The own-family scientific operation remains morphology-associated tissue-response
inversion: fixed B molecular coordinates, a signed source-to-recipient response,
nuisance profiling, and native observed-count risk. A response coefficient is an
effective predictive association, not an identified molecular causal effect. The
new learning construction makes complete-slide coupling compatible with bounded
image activation memory and gene-block loss evaluation. It preserves all native
supports and each patient's complete mask denominator; sampling supports to fit
memory would instead change the operator, global summary and objective.

The task-specific improvement is **compression of native masked gene-risk
adjoints into the direct hidden coordinates and molecular coordinates before
image replay**, together with independent per-case global solves and explicit
frozen-inventory context. It removes mandatory resident direct predictions and
gene adjoints from a training step, without restricting the direct full-gene head
to the molecular rank. It is a proposed capability/cost improvement, not a measured
accuracy gain. Implicit differentiation, checkpoint/replay and matrix-free solves
are established foundations, not new claims.

Inspected actual sources:

* `native_response_v002/model.py:237-291`: `_context` retains the whole slide,
  observation, graph and owner-bound adaptive prefix. `_features` uses a weighted
  local token mean after block11/norm and context CLS **before** block11. The
  global summary is the mean of the **frozen** inventory. `response_parts` builds
  trainable response coefficients and context scale from that inventory; A has no
  adaptive-local image path. The direct and reader paths share adaptive image weights.
* `operator.py:59-106`: response construction has actual intermediates E*C*C and
  E*3*m*K and cached blocks E*m*K. It is not E-only storage.
* `solver.py:296+`: ordinary nonzero RHS uses the differentiable finite PCG
  arithmetic; stopping decisions are detached. Exact A=0 has b/lambda. Exact
  A!=0,b=0 uses the separate first-order implicit adjoint in `_ZeroRhsResponse`.
* `training.py:43-61,135+`: the score pools observed entries over every case of
  one patient, then averages patients, with division by c_B squared in training.
  One AdamW update follows the whole B gradient; proposal verification is another
  forward traversal. Initialization, curriculum, C stacking and rollback are real
  parts of the learner, not optional accounting.
* `native_query_v001/encoder.py:193-246`: each current cache belongs to one encoder
  and one input object. It saves two complete 197-token prefixes on CPU. The local
  tail is trainable; context is a frozen prefix. Reference/adaptive modules and
  their parameter storage are distinct. Ordinary `no_grad`, not inference-mode
  tensors, is required for reusable prefix state.
* `native_paradigm_v001/image_views.py:133+`: the renderer currently borrows a
  resident contiguous RGB array and returns resident local and context views for
  every support. Bounded ROI workspace does not mean a streaming WSI reader exists.
* `observations.py`, `preprocessing.py`, `contracts.py`, `persistence.py`: fitted
  transforms are B-only, V and c_B are frozen during neural fitting, original
  axes/IDs are checked, and H-only export excludes targets, optimizer and caches.

Source evidence and deductions below are distinct. Reading index line 200 routes
to the locally cached original *Deep Equilibrium Models*, Sections 3.1.2-3.1.3,
Theorem 1/Eq.11 and the beginning of Section 3.2, reread here at
`work/skill_model_reset_20261014/research/deq_v1.txt:193-285`. Its implicit
derivative removes iteration-history storage, not storage that scales with the
number of tissue supports. Earlier `knowledge/count_solver_construction_20261014.md`
Section 5 already distinguishes adjoint residual from forward-state gradient error.
Only these selected original sections were reread; no new literature sweep or
complete-paper/reproduction claim. Primary identity: https://arxiv.org/abs/1909.01377.

## 2. Full computation and finite objective

For each complete case s independently, use n supports, G panel genes, e image
embedding width, C inventory categories, m=f+l response channels, K molecular
coordinates, E directed edges, head width w and q nuisance columns. Distinguish
inventory C from the calibration split C, and embedding e from edge count E.

Let c_i be the frozen inventory simplex and cbar=(1/n)sum_i c_i. Let F_i and
stain_i be frozen observations. Adaptive local pooled image features and frozen
context CLS form a_i in R^(2e). Then

    x_i = [a_i,F_i,c_i,cbar]
    h_i = tanh(W_h x_i+b_h)
    eta_ig = W_o[g,:] h_i+b_o[g]; d_ig=softplus(eta_ig)
    r_i = [F_i, tanh(W_r2 tanh(W_r1 a_i+b_r1)+b_r2)]
          - W_bg[c_i,cbar]-b_bg
    S_i = sum_a c_ia tanh(U_self[a,:,:])
    T_ij = s(cbar) sum_abt c_ia c_jb k_ijt tanh(U_edge[a,b,t,:,:])
    s(cbar)=1+0.25*tanh(W_ctx cbar+b_ctx)
    (Az)_i = S_i z_i + sum_(i<-j) T_ij z_j.

The complete fixed graph uses original centers/components and its original
radius/kernel normalization. Neither a subset query nor a microbatch rebuilds it.
All edges, even between different image chunks, remain in the same case solve.
Separate cases of the same patient do not share a K system or nuisance intercept;
they share parameters and the patient's loss denominator. Concatenating slides
into one nuisance solve changes Q and is prohibited.

Flatten r to nm and z to nK. With W=diag(omega), nuisance matrix N in R^(nm*q),
R=N'WN+gamma I, and positive lambda, gamma, omega, define

    Q=W-WN R^-1 N'W,   Ksys=A'QA+lambda I,
    b=A'Qr,            z*=Ksys^-1 b,
    u=d+c_B z V',      f=ReLU(u),  p=d+alpha*(f-d).

Here N repeats response-channel constants and the three frozen stain coordinates,
so q=m+3 in the actual model. N is not learned currently. Positivity makes Q
positive definite and Ksys >= lambda I in exact arithmetic; singular A is legal.
For q=0 Q=W, all N/gamma paths are explicitly zero. V[G,K], c_B, panel identities,
inventory transform and masks are frozen preparation; they are not neural parameters.

For B, D_p=sum_(s:patient(s)=p)sum_ig M_sig, P=#B patients, and

    L = sum_sig M_sig * [(f_sig-y_sig)^2 + beta*(d_sig-y_sig)^2]
                         /(P*D_patient(s)*c_B^2).

The current joint stage trains f (alpha=1), beta=1-(j+1)/J and terminates beta=0.
Warmup uses d alone; eco uses its own prediction. D_p is computed once from the
complete fitted panel/masks, not per chunk, case or currently usable genes. B
patients with D_p=0 fail; a case with no observed entries can contribute zero risk
without changing the remaining patient weight. True zeros are observed; masked
NaNs never enter multiplication or subtraction. Read observed entries first or
replace missing values with safe constants before arithmetic. No mask-dependent
operator or global image summary is introduced.

## 3. Two derivative contracts, settled before implementation

### F: preserve the current finite algorithm first

The first implementation frontier is F. Detach the first image pass into leaf r,
S,T,omega,N,lambda,gamma, then run the same finite solver with its differentiable
arithmetic. Compute the loss upstream t=dL/dz in gene blocks. Backpropagate
`<t.detach(),z>` once to those leaves and replay image/head/block construction
with the resulting adjoints. Ordinary nonzero RHS retains all derivatives through
the weighted diagonal preconditioner, Cholesky, PCG step sizes and iterates.
Stopping decisions are held as the same observed branch. This is the exact
chain-rule decomposition of that finite computation, subject to identical
replay and finite arithmetic; it does not claim exact inverse differentiation.

At A!=0,b=0 F calls the same custom first-order zero-RHS operation and preserves
its finite adjoint/report/failure behavior; equivalence means the same custom
gradient, not an exact real-arithmetic solve. At A=0 it preserves b/lambda. A small
nonzero b satisfying the initial tolerance currently returns b*0 with zero finite
gradient; F preserves this branch. Equating it to a nonzero implicit derivative
would be a concrete error. No second derivative is promised.

F eliminates the all-image activation graph, but retains the **response solver's
finite unroll graph**. Its memory is not independent of PCG iteration count.
The initial F source may therefore reject a case whose nonimage graph exceeds a
declared cap. Optional exact finite replay can checkpoint PCG states at fixed
boundaries and reverse recomputed segments, including preconditioner derivatives,
accepted step count, reduction order and detached branch tape. This trades
recomputation for memory, has its own tested implementation obligation and is not
present in v002. It is unnecessary to promise this optimization for initial F.

### I: a NEW all-RHS implicit-gradient contract

The later I route targets z*, and performs primal and adjoint solves without an
iteration graph for every RHS. It is a deliberate new gradient contract, never
silently substituted into F or called exact-equivalent to its early-stopped PCG
gradient. F versus I must have their own gradient-mode metadata and comparison.

For exact z=z*, t=dL/dz, solve Ksys v=t. Put e_r=r-Az, a=Av,
q_e=Qe_r, q_a=Qa. The full first-order differential is

    dL_implicit = v' [db-(dKsys)z]
       = <q_a,dr> + <q_e v' - q_a z',dA>
         + a'(dQ)e_r - (v'z) dlambda.

Thus each existing block gets

    barS_i = q_e,i v_i' - q_a,i z_i'
    barT_ij = q_e,i v_j' - q_a,i z_j'
    barr = q_a;  barlambda = -sum_i v_i'z_i.

The `-q_a z'` term is essential at nonzero primal state. Reusing the v002
zero-RHS VJP `v' A'Qr` at nonzero z omits dKsys*z and is wrong.

For nuisance/weight derivatives let h_e=R^-1 N'W e_r, h_a=R^-1 N'W a,
e0=e_r-Nh_e and a0=a-Nh_a. Holding z,v fixed,

    baromega = a0 elementwise e0
    barN = -(W a0) h_e' - (W e0) h_a'
    bargamma = h_a' h_e.

These are the bilinear derivative of a'Qe_r, not the derivative of a quadratic
with a mistaken factor two. Contract baromega over supports for the shared
channel weights; multiply by the actual sigmoid bound derivative. Apply the same
chain rule to bounded lambda/gamma and tanh response coefficients. N is fixed in
the current model, so no update is applied to it, but its derivative remains an
independent mathematical equivalence check and supports a future explicit N model.

Contract barS with c_i and barT with c_ia*c_jb*k_ijt*s to get U gradients.
The context-scale gradient is sum_edges <barT_ij,T_ij_unscaled>; pass it through
0.25*(1-tanh^2)*[cbar,1]. Both sender and recipient inventories would require
derivatives if ever made trainable. They are frozen here, so no invented adaptive
image-to-A edge exists. Background parameters still receive -barr through every
case; direct/reader image parameters receive their separate paths and their sum.

For exact b=0,A!=0: z=0, e_r=r; retain barA=q_e v', barr=QAv,
barlambda=0 and the Q/N/omega/gamma derivatives above. A cancelling nonzero r is
not the same as r=0. At r=0, barA and Q-parameter derivatives vanish, but barr
can be nonzero. At A=0: v=t/lambda, barr=0, barA=(Qr)v', and Q/lambda gradients
are zero. Never suppress A's derivative solely because the output z is zero.

## 4. Native gene-block compression and the exact two image passes

Use fixed support chunk size B_s and gene block size B_g. For derivation allow
the deployed mixture with fixed alpha. Set w_sig=M_sig/(P D_p c_B^2),
g_p=2w*(p-y), indicator s_ig=1{u_ig>0}, and direct curriculum g_extra=2beta*w*(d-y).
The current B inverse stage uses alpha=1, beta as above. Per block,

    g_d=(1-alpha+alpha*s)*g_p + g_extra
    g_correction=alpha*s*g_p
    g_eta=g_d*sigmoid(eta)
    t_i += c_B sum_g g_correction_ig V_g
    barh_i += sum_g g_eta_ig W_o[g,:]
    gradW_o[g,:] += sum_i g_eta_ig h_i; gradb_o[g] += sum_i g_eta_ig.

Masked target/gradient entries are exactly zero. The softplus derivative must
match the backend's actual threshold branch (current PyTorch default softplus
uses a linear high-input branch), not blindly sigmoid for every finite eta.
Above `sigmoid(eta)` denotes the smooth mathematical softplus; the implementation
uses the actual saved/recomputed backend derivative, including the linear branch.

This compression needs h[n,w], barh[n,w], z[n,K], t[n,K] and response leaves;
neither d[n,G] nor its adjoint is mandatory resident storage. W_o[G,w], its full
gradient and Adam moments remain unavoidable model storage. Optional V or c_B
gradients would be c_B*g_correction' z and <g_correction,zV'>, respectively, but
the current preparation is frozen and these updates are forbidden. Alpha is a
post-fit scalar, not differentiable C training; its optional formal derivative
<g_p,f-d> does not authorize joint optimization on C.

For each optimizer step at one immutable parameter snapshot theta_t:

1. Validate the full B roster, preparation, complete per-case geometry/frozen
   inventory, all patient denominators, source/prefix leases and replay settings.
   Zero the global parameter accumulators once. Snapshot parameters, Adam state,
   counters, module flags and RNG state for rollback. No per-case optimizer step.
2. **Image pass 1, no_grad:** for one case, stream complete local197 prefixes
   through block11/norm in fixed support order; pool all 196 local tokens with
   the declared normalized native weights, concatenate frozen context CLS and
   compute r and h. Retain compact values on bounded CPU/disk storage. The full
   inventory summary was completed before this pass. No gradients are attached
   to frozen observations. The reference tail is not rerun per neural step.
3. Build the case's current S/T, omega, N, lambda/gamma and solve its whole-case
   z under F or I, with the declared branch and complete work report. The small
   response graph and its leaves may be on the same declared device; a CPU64
   bridge is a separately recorded backend choice, not a bitwise equivalence claim.
4. Visit support/gene blocks, compute eta,d,u,f,p and the observed loss, then
   accumulate t, barh and output-layer parameter gradients above. Discard block
   predictions/targets/derivatives after accumulation. Deterministic recomputation
   of eta from saved h avoids a hidden full-NG file. Saved optional scalar-risk
   accumulators are not a substitute for prediction artifacts when those are required.
5. Obtain response leaf adjoints: F reverses its finite graph; I solves the
   independent adjoint and uses Section 3. Only after successful complete response
   backward, replay S/T construction in edge/support blocks and accumulate its
   parameter gradients. Keep z,v detached in the implicit VJP; never detach the
   differentiable coefficient computation. Accumulate omega/N/lambda/gamma once.
6. **Image pass 2, grad enabled:** recompute a,h,r per support chunk with the same
   theta_t, prefix/input/state/RNG/precision and no hidden updates. Reverse the
   surrogate `<barh_det,h(theta)>+<barr_det,r(theta)>`. Add these gradients to
   output-layer/operator gradients. It recovers both direct and inverse image
   paths without retaining other chunks' image activations. Shared parameters
   accumulate every path once, even if a future implementation ties head weights.
7. Drop that case's temporary graph/adjoints; process the next case at theta_t.
   After all patients/cases and all derivative receipts are complete and finite,
   perform ONE AdamW update. The ordinary objective is additive over cases with
   fixed denominators, so serial case reversal is the same full gradient in exact
   arithmetic. Floating-point accumulation order must be recorded.
8. **Additional verification traversal:** at theta_(t+1), recompute every required
   branch's complete B objective under no_grad, with primal solves. This is the
   current source transaction's extra forward, not a third derivative pass that
   can be hidden by a “two-pass” label. Check finite values/deadline, then commit;
   otherwise restore the pre-step state. Source verification checks finiteness,
   not monotonic training-risk descent; do not invent an acceptance guarantee.

The two passes refer to adaptive image tails for gradient formation at theta_t.
Cold rendering, two independent prefix constructions, frozen observation fitting,
response solves, head gene traversals, verification, B finalization, C sealing,
export/reload and held prediction are additional charged work. No image replay
may occur after a parameter update using old adjoints. Cached h/r are invalidated
after each update; frozen-prefix and observation reuse requires its own valid lease.

## 5. Internal challenges and completed repairs

**All-slide context:** chunk-local cbar changes both direct/background values and
the edge scale. Repair: freeze a complete ordered H inventory before adaptive
passes; one per-case summary is broadcast to every chunk. If inventory were
trainable, add `(barcbar)/n` to every inventory row, plus its local direct,
background and both edge-role gradients. The current frozen cbar requires no
image gradient, while W_ctx and W_bg do. A future adaptive summary would require
collecting its complete value in pass 1 and accumulating its global adjoint before
pass 2; it is not silently supported by this current-source contract.

**Shared parameter double count/omission:** output gradients are formed during
gene compression, hidden/reader gradients during replay, response gradients from
one leaf VJP. Repair: use a single named-parameter accumulator and a contribution
ledger. No extra full loss.backward after manual output accumulation; no removal
of the direct path merely because z came from an inverse. Tied parameters sum
contributions; parameters and storage identities are checked for unlawful aliasing.
Preserve the distinction between an absent gradient (`grad=None`) and a connected
zero gradient. AdamW skips the former but can decay/update momentum for the latter.
In particular, initializer lambda is absent from the loss. Allocating zero gradients
for every active parameter would silently change the finite optimizer algorithm.

**ReLU and finite solver boundaries:** derivative at u=0 is the actual backend's
zero subgradient, not a classical differentiability claim. Repair: store block
activation-sign fingerprints or recompute and compare before VJP; preserve exact
zero conventions. Do not classify numerically near-zero u as differentiable.
Separate a stable-active-set gradient comparison from kink/subgradient contract
tests. F and I differ also at small nonzero RHS early stops; this is explicit.

**Replay boundary is not pooled CLS:** late attention operates on the complete
local197 sequence. Repair: persist/replay all local197 tokens; pooling before
block11 changes the model. The context value is the prefix CLS, not a separately
adapted context tail. Distinct role caches preserve this convention.

**Residual-only backward error bound:** rho_a/lambda bounds adjoint solution
error at its supplied RHS, not all parameter-gradient errors. Repair: use Section 6
with primal error, changed loss adjoint, dKsys*z and direct-path terms. Exact
zero RHS is treated analytically; nonzero RHS never borrows the zero-only formula.

**Hidden full NG and preparation:** caching d and its gradient defeats a gene
streaming claim. Repair: compress through the actual full-gene affine layer to
barh/t and account separately for mandatory assay storage and sealed predictions.
Preparatory dense arrays are a distinct implementation frontier (Section 8), not
claimed removed by streaming the neural joint stage.

## 6. Precision, approximate solves and equivalence obligations

The mathematical chain rule is exact for exact arithmetic and consistent state;
implemented equality is conditional. Image backbone computation is float32, head/operator
computation float64 in the current model. Native weights are float64, so the actual
weighted token pooling promotes the local values to float64. Preserve that promotion,
the sum and normalization order. Casting the feature and returning its
adjoint to float32 follows the actual cast VJP; it is not a float64 image gradient.
Support/gene batching can change GEMM kernels, reduction order and therefore
values, ReLU signs and PCG stopping counts. CPU versus GPU also changes arithmetic.
Report the reference backend, dtype, deterministic settings and tolerances.
No blanket bit-exact or arbitrary-device equivalence follows from the derivation.

For I let ztilde have fresh residual r_p=b-Ksys*ztilde, rho_p=||r_p||. Then
||ztilde-z*||<=rho_p/lambda in exact arithmetic. With ttilde=t(ztilde) and fresh
adjoint residual r_a=ttilde-Ksys*vtilde, rho_a=||r_a||,

    ||vtilde-v*|| <= (rho_a+||t(ztilde)-t(z*)||)/lambda,
    v*=Ksys^-1 t(z*).

For any unit parameter direction xi define b_xi and K_xi. The implicit-part error
obeys

    |vtilde'(b_xi-K_xi*ztilde)-v*'(b_xi-K_xi*z*)|
      <= ||vtilde-v*||*||b_xi-K_xi*ztilde||
         + ||v*||*||K_xi||*rho_p/lambda.

Add the corresponding direct-loss-gradient change with z. A scalar residual
alone is not a global parameter-gradient certificate without these sensitivity
bounds. On a fixed ReLU active set, the masked-square loss gives a finite affine
t(z) operator, with row Hessian 2*c_B^2*V'*diag(w_i*(alpha*s_i)^2)*V;
its operator norm times ||ztilde-z*|| bounds the displayed t difference. Across a
ReLU kink the chosen gradient can jump; no smooth Lipschitz claim is made. A
sufficient sign margin for a coordinate is |u_ig| greater than
c_B*||V_g||*rho_p/lambda plus an explicit arithmetic-error allowance. ReLU's
forward 1-Lipschitz property still gives a mean-error bound when the gradient
bound is unavailable. The correction must use the same z and V as deployment.

Fresh b-Kz and t-Kv are computed using the actual implemented operator, not just
recursive CG residuals. R factorization/roundoff and operator accumulation error
also affect these bounds; label them numerical exact-arithmetic estimates unless
certified arithmetic error is supplied. Finite iteration/deadline failure aborts
the step. No silent lambda inflation, tolerance loosening or implicit/direct fallback.

For F, compare against the complete v002 finite graph at the same source/branch,
with deterministic unrolled arithmetic and same parameters. Agreement is a
decomposition check. For I, compare against an independently assembled tiny
dense A,Q,Ksys and differentiable dense solve, away from kinks; do not use F as
the analytic truth at unconverged iterates. In a prospective constructed check,
independently show F versus I convergence as tolerances tighten, retaining a
deliberately truncated nonzero example where they differ. None of these checks
has been executed by this worker.

## 7. Image source, geometry, cache and read-guard contract

The proposed NEW `ResponseRegionSource` is H-only. `describe()` must supply an
immutable source identity and version, original ordered support IDs, all original
global centers/component IDs, dimensions, RGB channel/alpha/color convention,
coordinate transform, image-pitch recipe, file/region provenance and available
decoder/read limits. Unknown MPP/capture remains unknown. `read_region()` returns
one explicit integer-bounded RGB_UINT8 ROI and its read receipt, with an exact
coordinate convention and no RNA-derived content. `close()` releases handles.
There is no implemented WSI reader here. A future OpenSlide/other decoder needs
its own inspected version/license/geometry/color and error contracts before use;
no implied installed runtime or supported format claim.

All global geometry, component inventory and bounds are admitted before any
chunk is rendered. Retain the source nominal boxes, output centers, bilinear tap
halo, white-padding-before-normalization and clipped-bag weights of image_views.
Rendering a cropped ROI then resizing it is not equivalent. Decoder level,
orientation, channel order, alpha compositing and coordinate transform must be
explicit. A different pyramid level/resampling recipe is a new input recipe, not
an unnoticed optimization. Reads that exceed the declared ROI/decoder workspace
or return incomplete pixels fail. A pre-decoded RGB region adapter is the smallest
constructible source; it does not prove real WSI integration.

Current full-slide validation hashes full arrays and clones counts, and current
`_context` strongly retains the slide. Repeatedly constructing current full-slide
objects around chunks would both violate complete-slide semantics and retain
unbounded data. NEW manifest/chunk classes must separate a full immutable case
roster from materialized image chunks. Old classes remain unchanged.

Chosen initial cache policy: **distinct reference and adaptive cache roles**.
Do not pass a reference `NativePrefixCache` into the adaptive encoder or forge
its owner/input versions. A bounded reference chunk makes its own cache, computes
the fixed descriptor (including frozen local late mean/std, prefix context CLS,
RGB means and geometry), persists only fixed descriptors/results, then releases
the chunk/cache. A separate adaptive chunk constructs and persists complete
local197 and context197 float32 prefix shards. A NEW typed role-specific shard
store is required for disk replay; current caches cannot simply be deserialized
under a new input owner. Each shard binds role, frozen-prefix content identity,
original support slice, recipe, input hashes, shape/dtype, boundary and payload
hash; a transaction lease binds the exact encoder and allowed snapshot.

Reference/adaptive identical-prefix computation is paid twice under this policy.
No dualbinding/shared-prefix optimization is part of the first implementation.
Context CLS-only disk reads are allowed in the NEW compact replay interface
because the inspected model uses only that value; the preserved shard still
records the complete prefix and its identity. Changing local197 to local196/CLS
or applying the adaptive tail to context is prohibited.

Before each step, validate immutable manifest/source closure, case/panel/geometry
and all referenced shard hashes once; each loaded chunk is bounds/hash checked.
At a replay boundary check theta_t version, selected flags, prefix version,
source lease and saved feature/branch fingerprint. Mutable sources require
initial/final full-file byte hashing plus per-used-region identity and replay
checks, or an actual immutable snapshot capability; file mtime alone is not a
content identity. Full hashes cost full input I/O, including WSI file bytes, and
are charged. A hash is integrity/provenance, not an authenticity signature.
Unexpected concurrent modification fails; it does not trigger unrecorded retries.

The backbone remains eval; no stochastic augmentation is introduced. Save private
initialization generator state/seed, any permitted per-chunk RNG state and the
global RNG state before the transaction. If a future selected module has dropout
or mutable buffers, replay must restore the exact state/output or reject that
module. Batch-dependent normalization, nondeterministic scatter kernels and
different microbatch membership invalidate exact replay unless separately
controlled and tested. Record all source, framework, backend, dtype and execution
flag versions. Version counters are used within a live object; content hashes
and semantic identities are needed across processes/disk restoration.

## 8. Complete fit, controls, calibration and export

**B preparation is part of the algorithm.** Current code materializes union/panel
counts and all raw descriptors; it is not a streaming implementation. NEW
preparation must scan original assay blocks to produce per-patient/per-gene counts,
sums and panel eligibility/ranking, then patient selected-panel denominators,
constant means and global second moment. Preserve original lexical tie handling
and the finite source formulas. Fit descriptor mean/variance with patient support
weights 1/(P*n_patient), seeded signed QR and finite weighted inventory clustering.
Descriptors require n*(3e+8) CPU/disk numbers; every farthest-center and k-means
pass and tie rule is charged. Save/validate the fixed transforms before C/held use.

Molecular axes retain the existing finite algorithm: row-masked KxK ridge solves,
patient-centered/scalar-scaled residuals, V gradient, step-size formula and signed
QR at each axis iteration. Gene blocking accumulates row V_M'V_M and V_M'y_M,
then Z and the GxK gradient, with a second residual pass for objectives. Either
store n*K*K row Grams or recompute them in bounded row/gene blocks; charge the
chosen tradeoff explicitly. Axis ridge is axis_ridge*D_p/n_patient in axis fit;
residual-teacher ridge is the distinct source axis_ridge constant. Mixing these
two formulas would change the source algorithm. No scalar-risk rewrite silently
claims bitwise equality to the current reduction order.

**Warmup:** direct full-gene masked risk, same patient weights and one global
update. **Residual teachers:** freeze warmup direct snapshot; compute each
patient's per-gene observed residual mean over all its cases, then centered masked
row ridge solves using frozen V. A direct prediction can be gene-streamed into
patient sums and teacher sufficient statistics, but normally requires two head
traversals (means first, centered row RHS next). Store teacher Z[n,K], not NG
targets; retain the original count/mask store. All teacher solves are fitting work.

**Response initialization:** image/direct parameters are outside the optimizer;
cache a at the fixed image snapshot, then optimize the source response score
e'Qe/(P*n_patient*m) with e=r-A*teacherZ and its declared self/edge mean-square
penalty weighted n_case/(P*n_patient). For this explicit quadratic, barr=2Qe and
barA=-2Qe*teacherZ', plus Q derivatives from e'(dQ)e (Section 3 with a=e_r=e).
Add the actual block penalty derivatives and denominators. Lambda is absent from
this objective, so no invented lambda task gradient. A frozen image snapshot may
be reused across these initializer iterations; r changes with reader/background
weights and must be refreshed. **Joint:** Section 4's full B inverse/direct
curriculum, then B no-grad finalization. AdamW stages use the source's reset and
parameter memberships. No early reuse of an optimizer from another arm.

**Independent controls:** same-B direct and full-F direct use the same streamed
full-gene path with independent weights/optimizers/preparation; full-F fits B+C
with the common original B gene SET, then aligns predictions to original B gene
ORDER. It may have different scales/order. The eco control has a complete graph
feature table x[n,2e+f+2C], hidden[n,w], edge messages and receiver aggregates.
Stream edge messages/adjoints with both receiver and sender feature gradients;
accumulate the complete barx before image pass 2. Its nonlinear message/update
computation cannot be replaced by the inverse VJP. Replay edge MLPs in blocks
with deterministic scatter; cache aggregates or recompute and charge it. E*width
resident messages are avoidable in NEW code, but full x/hidden/aggregate storage
and graph passes remain. Do not call equal step count an optimum or fair compute
certificate; report actual complete work for every independently fitted arm.

**C calibration:** freeze the B predictor. Seal every complete C H-only d and f
before target arithmetic, on disk if needed (16*n_C*G payload bytes). Pool
observed C entries within patients; exclude only explicitly unusable C patients
as existing source does, and report them. Accumulate a=sum w*(f-d)*(y-d),
b=sum w*(f-d)^2; alpha=clip(a/b,0,1), or 0 for no usable C/b=0. Preserve the
source's finite saved-arithmetic mixture rechecks and bounded halving-to-zero
recipe, including d+alpha*(f-d). Rechecks are disk gene passes, not new fits or
new H passes. This is aggregate finite-C calibration, not per-patient/population
safety. No final F refit for the response arm and no held RNA calibration.

**H-only export/deploy:** NEW schema records derivative mode, finite solver
recipe/tolerances, precision/backend convention, complete source closure, image
recipe, fitted inventory/axes/scalar/panel, both selected image tails, active head
weights, alpha and original ancestry hashes. It excludes optimizer/RNG, target
arrays, teacher Z, query images and caches. Check bounded metadata/archive and
numeric identities before any factory, as current persistence does. Prediction
gets a new complete H manifest, constructs frozen inventory/geometry, obtains r
with bounded image chunks, solves its whole-case z, and streams requested genes
and support outputs. Subsetting output never changes the solved roster. All four
arms/held cases must be sealed before once-only held truth; saved-only rescore
uses saved predictions/truth with original axes. Persisted predictions still cost
8*n*G per full panel/arm, independent of gradient streaming.

## 9. Full resource and failure accounting

The resource plan fixes B_s, B_g, edge chunk B_E, maximum n/E/G/C/m/K/q,
CPU/accelerator/disk/decoder/prefix budgets and a cooperative deadline **before
opening an opaque source/factory**. Dynamic actual sizes can reject; they cannot
silently reduce the roster, panel, steps or comparator opportunity. Graph
construction retains source spatial bins, checks candidate neighbor distances
and rejects E>max_edges. Dense spatial bins can require O(n^2) candidate checks
even though the saved admitted graph is bounded. Never advertise graph setup as
unconditionally linear in E.

Known payload/storage terms for one case (excludes allocator/library workspace):

| Object | Bytes / dimensions and persistence |
|---|---|
| Current resident RGB | 3*H*W uint8, borrowed but physically resident; absent only with a NEW region provider |
| Current full image views | 8*n*3*224^2 bytes for two float32 views; NEW live views 8*B_s*3*224^2 plus ROI workspace |
| Adaptive prefix store | 8*n*197*e bytes for two float32 prefixes on disk; live chunk 8*B_s*197*e plus late activations |
| Reference prefix | Separate live bounded two-prefix chunk; discarded after descriptor construction, not free shared reuse |
| Native geometry | weights n*196 and positions n*196*2 plus geometry/centers in float64, unless a NEW exact implicit representation is validated |
| Frozen descriptors/observations | Raw 8*n*(3e+8), fixed 8*n*f, inventory 8*n*C, stain 8*n*3, global summary 8*C; raw descriptors may be evicted after fit/transform receipts |
| Graph | 40*E payload bytes for two int64 indices and three float64 kernels, plus bins/order/IDs and working lists |
| Response blocks | 8*(n+E)*m*K if stored; generation workspace 8*(B_E*C^2+2*B_E*3*m*K), plus self-block chunk; never E-only |
| N/precision | Current explicit N: 8*n*m*q; NEW exact one-hot/stain generation can store 8*n*3 plus q*q factor/Gram and bounded N chunks; derivative VJPs still visit nmq entries |
| Solver vectors | Constant-number nK and nm vectors for I; F additionally retains finite-unroll history (below) |
| Compact learning table | a[n,2e], h/barh[n,w], r/barr[n,m], z/t/v[n,K] in float64 as needed; CPU/disk, serial-case peak |
| Counts/mask | Original assay 8*n*G_assay plus n*G_assay boolean payload, often larger than panel; aligned panel disk may add 9*n*G; no zero-cost target store |
| Output block workspace | O(8*B_s*B_g) times explicit live eta/d/u/p/adjoint buffers, plus target/mask and V/W rows |
| Parameters | Two backbone objects plus all selected/inactive owned heads, full W_o[G,w], V[G,K], response C*m*K and 3*C^2*m*K coefficients; gradients/Adam moments/rollback copies additionally |
| Required output | C seal 16*n_C*G; held predictions 8*n_held*G per arm; truth/score arrays and manifests additionally |

For n=4000,e=768, the source's two returned float32 view arrays alone are
4,816,896,000 bytes and its two saved prefix arrays are 4,841,472,000 bytes per
cached complete slide. These are formula evaluations, not measurements; exclude
RGB, concatenation copies, activation/descriptor/model storage and other cases.
They explain why simply adding an adjoint to resident current APIs is insufficient.

With stored blocks, one A or A' application costs O((n+E)mK), and Q application
O(nmq+q^2) for one RHS after a factor costing O(nmq^2+q^3). Fresh residual
verification adds another Ksys matvec per accepted PCG proposal in the current
solver; do not count only the recursive update. One current Ksys matvec has one
A, one Q and one A', plus lambda*z. Initial b adds Q and A'. I has separate
primal and adjoint iteration counts I_p/I_a, factor reuse allowed only under
identical coefficients/precision/ownership. Its VJP needs Az,Av,Qe,Qa and two
nuisance regressions (some exact work may be reused with explicit accounting).

Response construction costs are the actual staged terms n*C*m*K,
E*C*C, E*C*C*3*m*K, E*3*m*K and E*m*K; backward/reconstruction has its own ledger.
Store blocks once per theta_t or regenerate each matvec in B_E chunks. The latter
adds the construction cost for every traversal; no speed claim accompanies the
lower storage. A low-level gather/scatter or page cache can still hold larger
temporary arrays; measure it rather than relying on asymptotics.

F's solver history is at least iteration-dependent O(I_p*nK) and includes nm
precision vectors, operator gather/scatter values and saved preconditioner inputs.
A conservative planning envelope is O(I_p*((n+E)*m*K+n*m*q+nK+q^2)) numbers,
plus blocks/parameters; this is not an exact backend allocation count. Use a
measured saved-tensor/peak receipt for source acceptance. I removes this history,
but keeps O(n(m+K)+q^2) solver data and (n+E)mK blocks unless regenerating them.
No dense nm*nm Q or nK*nK Ksys is formed outside an independent tiny reference.

Per gradient transaction, count two adaptive local-tail passes and one tail VJP,
gene products O(nG(w+K)) plus their backward contractions, graph/Schur work and
every source/prefix/disk traversal. Cold preparation pays 2n reference prefix
views + n frozen-reference local tails and 2n adaptive prefix views; repeated
image render/region reads can be avoided only by storing the views, whose disk
bytes/read cost then appears. It also pays descriptor statistics, clustering,
masked axis fits and residual-teacher solves. Add proposal verification, final B,
C seal, all state export/reload factories and held inference. Global model copies,
Adam states and rollback snapshots can dominate the supposed saved activation
memory, especially with two real backbones.

A read ledger records attempted/returned bytes and calls separately for source
metadata, full hashes, decoded ROI, prefix writes/reads, descriptor/assay blocks,
solver block/vector traffic, prediction writes and rescore. A work ledger records
attempted/completed primal and adjoint matvecs, Schur factorizations/solves, prefix
and tail view counts, image VJPs, head blocks, preparation solves, optimizer
attempt/return/commit/rollback, validations and elapsed time. Unknown decoder,
factory, allocator and library-internal work remains UNKNOWN. Sampled own-process
RSS is not a continuous process-tree peak; cooperative checks cannot preempt an
opaque decoder/kernel. Disk quotas and array bounds are enforced before allocation.

On any incomplete solve, failed backward, replay mismatch, nonfinite value,
changed input/state, I/O exception, budget or deadline: append the failed phase's
actual partial work; restore parameters/optimizer/RNG/buffers; discard all
uncommitted gradient/output seals; mark the attempt FAILED/INCOMPLETE. Raw failure
evidence remains. No output is called a trained predictor until the entire fit,
C procedure and deployment export succeed. Recoverable state is not a proven
trainer-resume API. An incomplete proposed optimizer step never becomes a
committed prediction. Model cache invalidation and exclusive temp/output namespaces
are part of the transaction; cleanup must not erase other actors' files.

## 10. Independent equivalence plan and minimal NEW source frontier

Construction is complete before critique above; the following checks resolve
specific obligations, not a real study or an arbitrary test quota:

* Independent dense reference: construct A using explicit loops over receiver/
  sender blocks, Q with dense linear algebra and Ksys with a dense solve. Compare
  r,A,omega,N,gamma,lambda derivatives and all composed coefficients/context/
  background/direct/reader/image parameters. Include independent cases sharing
  one patient denominator; reject a concatenated-case Q reference.
* Full-graph versus two-pass F: same nonzero finite PCG branch and preconditioner,
  A=0, cancelling A!=0,b=0 with nonzero r, r=0, tiny nonzero initial-tolerance
  branch, nonuniform masks/unequal case sizes, beta>0, alpha in {0,interior,1},
  output gene reorder/subset and a cutoff-zero subgradient contract. Compare
  every active named parameter, not just r or one image tensor.
* Independently verify the gene-compressed barh/t versus a full-NG loss graph;
  include genes with no observations in a case, nonuniform counts, masked NaNs,
  high softplus threshold branch, nonzero context modulation, nonzero background
  and response weights, cross-chunk edges and E=0. Drop one path intentionally
  in an oracle negative control so the reference can detect the targeted defect.
* I versus dense root derivatives: nonzero and zero RHS, q=0 and q>0, trainable
  test-only N and omega, ill-conditioned but legal lambda, primal and adjoint
  cap failures and deliberately approximate solutions demonstrating the primal
  dK*z error. Preserve negative F-versus-I early-stop difference.
* Replay/source guards: changed image shard/selected state/flags/RNG/context
  inventory/order/geometry/prefix owner; late exception rolls back one full B
  update, leaves no committed partial prediction and retains the live report.
  Bounds use formula + actual allocation/I/O receipts, never formula alone.
* Independent invented source-provider comparison to resident ROI rendering,
  including boundary white padding, halo, nominal boxes, coordinate conversion,
  full summary and full graph. No actual WSI claim from that constructed adapter.

The **smallest first source slice** is a NEW package, proposed name
`src/virtualst/native_response_stream_v001/`, with no changes to accepted packages:

1. `contracts.py`: full-case immutable manifest, explicit gradient mode F, resource
   plan, support/gene blocks, source/prefix/replay leases and finite reports.
2. `regions.py`: bounded RGB-region provider protocol and constructed/resident-RGB
   adapter, complete geometry admission and exact source view recipe. Actual WSI
   decoder adapter explicitly absent until a later separately scoped slice.
3. `prefix.py`: distinct-role bounded prefix store and compact late replay, full
   local197 boundary and frozen context, no shared-cache bypass.
4. `learning.py`: named-parameter full-B accumulation, gene-block adjoint
   compression and exact F response-leaf replay; direct and initializer paths,
   transaction/verification. Reuse v002 solver as an inspected frozen dependency
   if the adapter can satisfy its types; otherwise a NEW explicit bounded port,
   with old source pinned and no inheritance claims from merely copied code.
5. `preparation.py`: streamed original-assay/panel/axis/inventory/teacher adapters
   preserving finite recipes and ancestry. It can initially disclose disk-backed
   arrays; it must not claim resident-NG removal before this module exists.
6. `deployment.py`: own schema/model-state adapter and complete-case streaming
   prediction; preserve v002 preflight semantics before any factory.

This first frontier establishes genuine fullslide **F** image/gene replay. An
all-RHS I solver is a subsequent NEW module/version with its explicit gradient
contract and paired F comparison, not a prerequisite disguised as a solver fix.
The direct/eco/four-arm adapter and actual region reader remain explicitly scoped
extensions if omitted from that minimal first slice; no whole-production completion
claim follows from the smaller slice alone. Root must register exact ownership
before any source is authored. These filenames are a proposal, not existing code.

Losing regimes: small cases where replay/I/O costs exceed activation savings;
large G where full head/Adam/output disk dominates; large C/m/K or dense graphs
where response construction dominates; small lambda or near-null geometry where
iterative solves/VJPs are expensive or unreliable; many ReLU margins near zero;
storage bandwidth/decoder limits; batch-dependent image layers; or lack of
predictable expression signal in H. Whole-slide coupling can also propagate
irrelevant context and overfit B. Full-F direct, same-B direct, eco, F versus I
and resident-versus-streamed same-forward are the distinct fair explanations.
Neither this algorithm nor a successful constructed gradient check predicts a
scientific gain, clinical usability, final mainline or real resource feasibility.

Worker terminal state: COMPLETE_STOPPED / ALLSTOP after final file verification.
Only the two authorized construction documents were written. Root intake and any
future NEW implementation remain separate; no actual scientific release follows.
