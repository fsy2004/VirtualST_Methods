# Bounded stacked-GEMM computation of the unchanged shared response Gram

Record `NTRI-METRIC-BLOCK-GRAM-20261021-001`; owner
`/root/metric_block_gram_math_v024`; sole hub V024
`01a15e53-1f4a-7ca3-a01c-cd984db6b1a6`; sole repository
`C:/Users/fsy/Desktop/VirtualST_Methods`. Status: COMPLETE INTERNAL
COMPUTATIONAL CONSTRUCTION; NEW KERNEL/DRIVER/PROVENANCE UNIMPLEMENTED,
UNEXECUTED, UNMEASURED; NO REAL CARD. Only this MD and its companion JSON
are owned. Existing field/optimized/metric sources remain byte-frozen.

## 1. Operation, scope and source boundary

This is a prospective implementation of the SAME raw-response Gram used by
native metric learning: pack bounded rows of weighted response features and
compute one dense `V.T @ V` per pack, then accumulate these pack matrices with
compensation. Standard matrix multiplication is an established implementation
operation. The useful positive method contribution remains the native-risk
metric learning operation in `native_metric_learning_v001`; this construction
can make its extra geometry computation more feasible. Neither lower wall time
nor a production bottleneck/speedup has been measured for the scalar prototype.

The inspected source `metric.py` uses scalar H=F F' dot products and per-edge
t-by-t compensated Python updates, scalar factor/solve/residual arithmetic,
and strict proof validation. Those choices are transparent reference behavior,
not a measured production scaling diagnosis. Its current proof/work/resource
schema is CLOSED and fixes `gram_scalar_updates=(N+E)*t*t`; its persistence
authenticates the exact five-file trainer closure. Substituting a kernel without
a new source/proof envelope would misdescribe the executed method.

This record changes no estimator, teacher/initializer, private baseline, native
objective, global nu, finite inverse/VJP, W/S proposals, U learning rate,
Euclidean AdamW, final C scalar or H-only deployment input. All original
admission, domain, source, lease, rollback and deadline checks remain.

## 2. Exact mathematical object and explicit source permutation

Use C morphotypes, global dictionary width D, local inverse width K, response
channels m, L=C+3*C*C, t=L*D and p=m*t. Full original B patient count is P;
`N_patient` is the sum of ORIGINAL full supports across ALL declared B cases
of that patient. The complete case and patient rosters are immutable.

At the immutable OLD S/context state,

    S_j = sum_a c_ja S_a
    F_j = [I_K; S_j] (I_K+S_j' S_j)^(-1/2)             [D,K]
    h_s = 1 + .25*tanh(sum_a mean_ALL_supports(c_sa)*w_a + b)
    a_s = 1/(P*N_patient(s)*K)                         >0.

The self feature phi_(j,j)[a]=c_ja, a=0,...,C-1. All edge coordinates are zero
for self. For a unique directed block e=(i<-j), self coordinates are zero and

    phi_e[C+3*(a*C+b)+r] = h_s*c_ia*c_jb*k_e,r,
    a,b=0,...,C-1; r=0,1,2.

Kernel signs and sender/receiver roles are preserved. Different directed
blocks remain separate; duplicate (sender,receiver) pairs reject BEFORE
squaring. Do not square the sum of distinct physical blocks or merge unrelated
edges. There is one self block per original support and no self edge.

Source U concatenates self[a,channel,d], then edge[a,b,r,channel,d]. Define
feature f=a for self, or f=C+3*(a*C+b)+r for edge, and

    source_index = (f*m+channel)*D+d
    channel_index = (channel*L+f)*D+d
    forward[channel_index] = source_index
    reverse[source_index] = channel_index.

Thus Z[channel,f*D+d]=U[source_index]. Permute g identically, and invert the
permutation for the final proposal. The old recipe identifier remains
`feature_channel_D_TO_channel_feature_D_v001`; roundtrip and streamed
little-endian int64 digests must match the explicit formula. No p-square
permutation matrix or response Jacobian is allocated.

For each admitted block e with sender j,

    L_e[f*D+d,k] = phi_e[f]*F_j[d,k]                  [t,K]
    Araw_e = Z L_e
    G0 = sum_s a_s sum_(e in s) L_e L_e'             [t,t].       (1)

This is exactly the same real-arithmetic object as the prototype identity
`(phi_e phi_e') tensor (F_j F_j')`. Stack rows

    V[e*K+k, f*D+d] = sqrt(a_s)*phi_e[f]*F_j[d,k].     (2)

Then `V'V=sum_e a_s L_e L_e'`; summing separate finite packs preserves (1).
The conceptual full metric is I_m tensor G0 and is never materialized. W,
teachers, RNA, precision, r and new backbone forward are absent from (1).

The original actual unit remains

    nu_B^2 = sum_s tr(Araw_s' Q0_s Araw_s)/(P*N_patient(s)*K),
    Q0_s = I-N_s(I+N_s'N_s)^(-1)N_s'; nu_B>=1e-8.      (3)

G0 does not replace (3); raw Gram energy is not the nuisance-profiled unit or
the native-risk Hessian. The native objective still uses its original observed
entry denominator `P*D_patient*c_B^2`, not `P*N_patient*K`.

## 3. One fixed prospective recipe; no algorithmic fallback

Recipe identifier `weighted_stack_gemm_full_symmetric_kahan_v001`:
CPU binary64, fixed prospective positive integer B response blocks per pack,
full t-column packs, dense ordinary GEMM with alpha=1,beta=0, fixed tile width
T=16 for matrix accumulation, final symmetric averaging once. B is frozen in
the new configuration before fitting, checked by exact integer shape arithmetic;
it is not reduced after failed admission. The final partial pack has its actual
row count. No diagonal, low-rank, feature-tiled recomputation, alternate packing,
unweighted GEMM, scalar retry or changed tau is an internal fallback.

**The sender-frame block size is fixed to ONE support in this version.** Use
the exact old `local_frames(inventory[j:j+1],S.detach(),spec)[0]` shape and
principal-root source once per sender, then reuse that F for its self and every
outgoing edge, including edges spanning several packs. Packs may cross senders;
no frame needs to survive after its rows have been copied into V. This deliberate
choice isolates the Gram reduction change and avoids a new batched-eigh finite
contract. It retains N frame/eigh entries and can lose if those dominate. A
larger sender-frame batch is another source/recipe version with an explicit
frame-perturbation obligation; it is not silently selected here.

Cases follow canonical `prep.B_case_ids`. Validate immutable CPU int64 edges,
finite fixed CPU64 kernels, original support bounds and complete simplex
inventory. Build two bounded int64 index arrays by stable bottom-up mergesort,
ordering `(sender,receiver,original_edge_index)` without `n*n` integer encoding.
Adjacent equal sender/receiver pairs reject. Each merge pass visits at most E
indices; compare/deadline counters are separate from arithmetic. Rebuild this
order once per Gram; this version has no adjacency cache. Source identities,
graph metadata, chart ball, original U sphere/W and all prepared guards remain.

For each case, compute context once over its COMPLETE inventory, bind the exact
integer denominator P*N_patient*K, its binary64 reciprocal and one sqrt. Generate
phi by the same old scalar multiplication association to avoid an additional
feature-reduction recipe. Reject nonfinite context, weights, phi, frames, V or
GEMM results, and nonzero-to-zero unresolved packing underflow. Gradual-underflow
error inside GEMM is treated by the arithmetic bound below, not inferred absent
from finite outputs. Check positive weights and sqrt, exact block coverage and
no input mutation through the entire operation.

    admit all payloads, opaque workspace, work and deadline BEFORE allocation
    G=0[t,t]; Cmp=0[t,t]; V=empty[B*K,t]; used=0
    for case in canonical_B_cases:
        validate_and_sort_unique_directed_edges(case)
        context, a_hat, q_hat=same_old_context(), reciprocal(P*N*K), sqrt(a_hat)
        for sender j in 0..n_case-1:
            F=local_frames(c[j:j+1], OLD_S, same_spec)[0]       # exactly once
            for e in [self(j)] + outgoing_sorted(j):
                phi=old_feature_recipe(e, OLD_context, fixed_c, fixed_kernels)
                write V[used*K:(used+1)*K,:] from q_hat*phi*F
                used+=1
                if used==B: flush(); used=0
        if used: flush(actual_rows=used*K); used=0             # no cross-case pack
    check original coverage M=N+E and exact old identities
    check raw symmetry; symmetrize once; check trace/s0/delta
    return G plus NEW kernel proof/work/error/source records

`flush` calls exactly one ordinary GEMM `Q=V_actual.T @ V_actual`. Its ordinary
dot length is R_b=used*K. For each T-by-T matrix tile, in fixed row-major order,
apply Kahan updates `y=Q-Cmp; z=G+y; v=z-G; Cmp=v-y; G=z`, using explicit `out`
buffers and the old G until v is complete. A hidden whole-matrix expression
temporary is forbidden. Scan outputs and all four temporary results for
finite values; accumulate their outward norm-error budgets. Do not build a
separate t-by-t response contribution for each edge or a whole-case V.

## 4. Finite relation to the scalar reference

Real equality (1) is proved algebraically. Binary64 equality is NOT asserted:
the scalar prototype first forms compensated H=F F', multiplies by a_s and phi
pairs, then compensates every block; this recipe squares a rounded sqrt weight,
rounds packed products, changes reduction order and compensates pack matrices.
An identical final digest or bitwise trajectory is neither expected nor required.

For a precise comparison, fix the SAME stored finite old context/phi/F/weight
leaves, and let `G_leaf=sum_e a_hat*L_e*L_e'` in real arithmetic on these leaves.
Let X_b be the unweighted exact real stack of phi*F, q=stored sqrt(a_hat),
`W_b=q X_b`, and V_b its actually rounded pack. Define epsilon_b as an outward
bound on `||V_b-W_b||F`. It can be computed from two packing multiplications
using `gamma_2*||abs(q)*abs(X_b)||F` plus a conservative entrywise additive
term `mu*((1+u)*Fmax+1)/(1-2*u)` for those two nested products, where Fmax
bounds every frame entry in the pack. Multiply that entrywise term by
sqrt(R_b*t) for its Frobenius bound; norms use fixed scaled/outward accumulation.
Exact denominator
rounding, phi rounding and mathematical frame approximation can be recorded
separately; both implementations share these leaves in this comparison.

With mu the smallest positive binary64 subnormal, u=2^-53,
`gamma_n=n*u/(1-n*u)` admitted only when n*u<1, a certified ordinary GEMM
implementation supplies the per-pack forward bound

    ||Q_b - V_b'V_b||F <= gamma_(2*R_b+2)*||V_b||F^2
                          + t*c_underflow(R_b)*mu/
                              (1-(2*R_b+2)*u).                (4)

Use representable minsub mu as a conservative bound on the rounding half-ulp;
never evaluate binary64 `mu/2` and silently obtain zero. Here `c_underflow`
is the integer bound from the ACTUAL certified backend's
multiply/add/FMA graph and gradual-underflow model; it is not guessed from a
BLAS function name. A source-verified ordinary dot graph with at most R_b
multiplications and R_b additions may use a conservative `c_underflow=2*R_b+2`.
Unsupported reduced precision, FTZ/DAZ or unbounded/unknown arithmetic is an
admission failure, not a license to use (4). No current backend certificate or
numeric execution is claimed by this mathematical packet.

The same-leaf error budget before assembly is therefore

    E_weight = sum_b |q_b^2-a_hat_b|*||X_b||F^2
    E_pack   = sum_b (2*||W_b||F*epsilon_b + epsilon_b^2)
    E_gemm   = sum_b right_hand_side_of_(4).

Every scalar bound, square and norm used here is outward-rounded with overflow
rejection. `||X_b||F^2=sum_e ||phi_e||^2*||F_sender||F^2` avoids a second t-square
matrix; the packing norm is also bounded by its actual stored values. The sqrt
weight discrepancy is bounded directly from the stored q and a_hat, not assumed
to equal one ulp of the final Gram.

For assembly, track rounding errors e1,e2,e3,e4 of the four Kahan operations.
The exact stored-value identities give `Cmp_new=e2+e3+e4` and
`G_J-sum Q=sum e1+e2_last-sum_(b<J)(e3+e4)`. Consequently the SUM of all four
outward Frobenius rounding-error bounds is a safe E_assembly. For any stored
rounded result z, use `(|u*z|+mu)/(1-u)` entrywise, then a scaled norm bound;
sum these norms with outward arithmetic. This requires O(J*t*t) checks, not
O(M*K*t*t) scalar dot evaluation. Add E_sym for the single rounded symmetric
average. Thus

    ||G_new-G_leaf||F <= E_new
        = E_weight+E_pack+E_gemm+E_assembly+E_sym.              (5)

The independent compensated scalar reference has its OWN E_ref relative to
G_leaf. It includes the rounded F-products/fsum contract, three contribution
multiplications and per-block Kahan assembly; it is not exact real arithmetic.
For certified fsum, an H_j bound may use
`epsilon_H <= gamma_(2*K+2)*||F_j||F^2 + D*c_H(K)*mu/(1-(2*K+2)*u)`;
then a contribution norm error is at most
`a_hat*||phi||^2*epsilon_H + gamma_3*a_hat*||phi||^2*||H_hat||F`
plus its additive underflow bound. Use the SAME per-operation Kahan error
identity for scalar assembly. If the full reference is not run, obtain a
conservative O(M) scalar envelope: bound each contribution norm, propagate
norm bounds for y,z,v, use their rounding bounds to set
`C_next<=eps2+eps3+eps4`, `S_next<=S+Q+C+eps1+eps2` and accumulate the error.
All arithmetic and fsum contracts must be source/version qualified.

The declared finite relation is `||G_new-G_reference||F<=E_new+E_ref`.
If the finite frame/context leaves differ, add explicitly

    E_frame <= sum_e a_hat*||phi_e||^2 *
                  ||F_new-F_ref||F*(||F_new||F+||F_ref||F),     (6)

and the analogous feature/weight perturbation terms. Size-one calls, fixed
backend/thread/mode and immutable inputs minimize this extra change; they do
not by themselves prove deterministic library output across processes/machines.
An old/new frame leaf digest match gives zero (6); otherwise an authenticated
bound or a qualified constructed comparison is needed. A frame-batched future
version must satisfy (6), including mixed-chart and eigensolver differences.

A future config must fix a finite positive error tolerance and require the
certified bound <= tolerance*max(1,||G||F); failure is INCOMPLETE_METRIC_ARITHMETIC.
This may conservatively reject a usable case. Constructed agreement on finite
fixtures supports those fixtures only; it does not certify all backend inputs.

## 5. Original factor, direction, gradient and transaction checks

Keep the raw symmetry discrepancy before symmetrization and the original
`metric_rtol*max(1,||G||F)` check. Require finite positive trace, s0=trace/t,
delta=tau*s0 and form Gbar=G/s0+tau I. There is one original scalar Cholesky,
positive finite diagonals, independent bounded factor residual, two families
of m RHS solves and their original residual tests. Stored C*C' defines the
actual SPD arithmetic metric. A failed certificate/factor is incomplete; no
clip, jitter, retry, tau/rate/cap adjustment or alternate metric follows.

Retain genuine metric KKT direction `d=-M^-1 g + beta*M^-1 u`,
`beta=(u'M^-1g)/(u'M^-1u)`, M=I_m tensor Gbar, original small-covector branch,
single bounded radial cleanup, tangent residual, outward STRICT negative g'd
for a nonzero direction, discrepancy of -g'd and d'(C*C')d, and the original
scaled sphere retraction. `FitConfig.operator_learning_rate` remains sole eta.
Finite differences in G can change the proposal; bitwise fitted equality is
not promised. A tiny perturbation may change stationarity/sign/domain admission.

The actual finite native backward is reused UNCHANGED, including W/S decoder
and S/U/context/nu paths, all B cases and the global normalizer VJP. G is
detached optimizer geometry. Compute the complete native covector, this Gram,
factor and ALL W/S/U proposals from the same immutable old state INSIDE the
backward closure. The inherited transaction does AdamW.step BEFORE proposal;
proposal only copies cached tensors. No metric is rebuilt after Adam-updated
context. Fresh proposed all-B true nu, finite native risk, leases and original
domain/solver/source checks precede one complete joint commit; any failure
rolls everything back and retains actual failed work. No combined finite-step
loss decrease or scientific efficacy follows from the U sign check.

## 6. Full workspace and predictable work admission

Let N=sum n_s, E=sum e_s, M=N+E, R=M*K,
`J=sum_s ceil((n_s+e_s)/B)` and R_b<=B*K. Before allocation, use checked integer
products and reject each array larger than the original per-array limit. A
conservative explicit ADDITIONAL envelope for this recipe is:

| Live items | Binary64 / index payload bound |
|---|---:|
| G, compensation, pack Q, normalized metric, factor, actual C*C', residual scratch, bounded copy | 8*t*t float64 |
| Packed V, no whole-pack broadcast/product/transpose copy assumed free | B*K*t float64 |
| Explicit T-by-T y/z/v/copy/symmetry/error scratch; T=16 | 8*T*T float64 |
| One-sender frame path mixed/E/root/basis/roots/inverse/frames and guards | 4*D*K+8*K*K+2*K+(D-K)*K+C float64 |
| phi, norm/error/context and bounded packing scratch | 4*L+4*t+8*C+64 float64 |
| U/g permutation, solutions, tangent/trial and old/new proposal scratch | 12*p float64 + 2*p int64 |
| Stable mergesort order + work arrays for largest case | 2*E_max int64 |
| Python objects, source/proof metadata, hash buffers | explicit bounded byte reservation |

The envelope intentionally overcounts sequential matrix phases. Packing must
write one feature/D slice directly into V; an `[B,K,L,D]` broadcast output or
implicit contiguous V/transpose copy must be admitted explicitly if actually
allocated. The ONE sender path uses its exact source operations; all operator
implementation/einsum/eigh/BLAS packing/allocator/thread/native-graph workspaces
require a positive, independently justified EXTERNAL reservation in addition
to known payload. Unknown workspace prevents an admissible claimed peak.

Aggregate admission includes already live model/baseline/prepared tables,
full inherited all-B nu/frame/response/nuisance tables, bank/engine caches,
live and upcoming gradients, native autograd graph if alive, Adam moments,
rollback snapshot, W/S proposals and every hash/state-dict copy. Full original
nu can still generate full-case frames separately; the small metric frame
block does not eliminate that inherited work. Caller-owned memory is counted.
Sampled RSS supplements this accounting; it does not prove peak or reservation.

The logical dense GEMM arithmetic is `sum_b 2*R_b*t*t=2*M*K*t*t` (mul and add
counted separately), compared with the prototype's `N*D*D*K` H work plus
`M*t*t` scalar contributions. The new route can perform roughly K times more
Gram contraction arithmetic to reduce Python dispatch. It also reads/writes
R*t packed scalars and J t-square outputs. Sparsity is deliberately not used
to claim fewer dense operations. Exact backend instruction/FMA/packing work
is source-specific and must not be fabricated as the logical formula.

One conservative NEW explicit operation admission bound is

    O_bound = 32*R*t + 8*R*t*t + 128*J*t*t
              +24*t^3 +96*m*t*t
              +4096*(p+N*C*C+E*C*C+D*D*K+cases).

This bounds admitted explicit scalar/packing/ordinary-GEMM logical arithmetic
and the retained downstream scalar checks; it is not an inherited image/native
autograd, sort, hash, eigensolver or actual machine-instruction bound. Record
these categories separately. `R_b` and nu guards are admitted before opaque
calls; a backend with a certified larger arithmetic count changes the bound
in a NEW configuration/recipe before fitting, not during a failed step.

Stable mergesort comparisons/moves are bounded by E_max*ceil(log2(max(1,E_max)))
per case (with the per-case counts summed), plus linear validation/traversal.
Count N chart/eigh entries and returns, cases context evaluations, N+E blocks,
R*t pack entries, J GEMM entries/returns and actual GEMM shapes, J*t*t Kahan
entries, exact finite/residual/norm checks, one factor attempt/return, 4*m
triangular RHS/solves, permutation/direction/retraction and all source/parameter/
graph/prepared/proof hash bytes. Hash logical tensor payload, file read bytes
and physical I/O are distinct. Model/source/lease guards can repeat; charge
each invocation instead of calling the input state free or H-only I/O-free.

Check deadline before/after every merge run, sender, pack fill tile, GEMM,
accumulation tile and factor/solve phase. BLAS/eigh cannot be interrupted by a
Python deadline. A hard wall bound additionally needs an enforced worker/watchdog
and a prospective bound for one admitted opaque call; a late return still fails
and rolls back with actual elapsed work. This packet establishes finite shape/
logical-work bounds, NOT a measured hard wall-time/throughput guarantee.

Losing regimes include small K/t where BLAS overhead/packing dominates; large K
where extra arithmetic dominates; B too small to amortize GEMM or too large for
memory/deadline; N frame setup, hashing/native replay or scalar factor t^3 work
dominating; extreme scales causing conservative error rejection; backend
thread/packing workspace or oversubscription; and unfavorable native metric
geometry already recorded in the learning packet. No production crossover is
known. B is a prospective resource choice, not an outcome-tuned rescue.

## 7. Minimal clean NEW-source interfaces and authentic provenance

Do not edit/import for execution, monkeypatch, replace bound globals in old
`learning`, call old `fit_native_metric` while claiming a new kernel, or clone
all five metric/nine field files. A future separate namespace may contain only
four NEW modules: `__init__.py`, `block_gram.py`, `block_learning.py`,
`block_persistence.py`; exact names/count are scoped by ROOT before source work.

`block_gram.py` owns frozen `BlockGramConfig` (B, recipe/CPU64/backend contract,
arithmetic tolerance, resource caps; ORIGINAL MetricConfig composition and no
eta), `preflight_block_resources(...)`, `build_shared_raw_gram(old,prepared,...)`
and `build_block_metric_proposal(...) -> (source_order_U_trial, proof)`, plus
the strict NEW validator. Reuse frozen original frame/source-identity,
permutation, scalar Cholesky/factor/solve/tangent helpers by explicit qualified
calls where their interfaces permit. A NEW work object can implement their
`add/snapshot/deadline` protocol truthfully. Reuse of private helpers must be
declared and pinned, not treated as a stable public API. The old complete proof
validator cannot accept this changed kernel/work/resource object.

`block_learning.py` owns a thin NEW full finite fit driver and joint transaction
closure. It composes the original prepare/warm/field initialization/U initializer/
native_backward/risk/transaction/C primitives and unchanged FieldResidualPredictor;
it does not copy estimator/solver/field files. This explicit new driver is
necessary because current `joint_metric` binds its own builder/config/validator
and the current fit function has no lawful kernel injection interface. The new
driver labels actual steps `native_metric_block_joint`; all old-state proposal
ordering and failure ownership above apply. New code reuse is not a claim that
the frozen old trainer executed those new labels or that old tests proved it.

`block_persistence.py` owns NEW authentic full report, token-sealed fit result,
outer method envelope/checker and exact source discovery. It composes the frozen
field compact forward capsule and its safe I/O/check helpers. The current metric
`current_source_pins` requires exactly five registered old files; its full report
requires the OLD schema/proof/counters. Neither is passed a disguised new report.
Validate the real NEW report first, then make the explicit generic forward-family
completion projection. No fabricated old full trainer row, `gram_scalar_updates`,
old operation/resource formula or old optimizer execution claim is inserted.

Prospective strict identifiers:

    virtualst.metric.block_gram.proof.v001
    virtualst.metric.block_gram.full_fit.v001
    virtualst.native_response_metric_block.h_only.v001.directory
    native_metric_block_field_inverse / native_metric_block_joint

The NEW CLOSED proof contains: original dimensions/field+fit+metric configs and
sole eta; explicit permutation recipe/digests; old U/S/context/native covector,
preparation, complete case/patient denominators and graph/inventory identities;
kernel config/order/packing and frame size-one recipe; actual reciprocal/sqrt
records; streamed frame/phi/pack descriptor and payload digests; raw Gram,
normalized metric and factor digests; symmetry/trace/s0/delta; old true nu;
factor/solve/tangent/sign/retraction diagnostics and branch qualifications;
separate certified finite error components; NEW exact workspace/operation and
observed work categories; original failure/commit linkage. Streamed chunk digest
chains plus exact chunk/row/block counts keep metadata bounded; no retained V
or all-chunk matrices are needed. New source/test closure identities are distinct.

The backend record binds ACTUAL Python/PyTorch and loaded BLAS/LAPACK library
versions, build/shared-library hashes, CPU/ISA dispatch, thread configuration,
rounding/FTZ/precision modes, selected GEMM operation/source path and its verified
arithmetic/workspace certificate. A name/version field alone is not that proof.
Such a certificate is currently NOT obtained. Source/runtime authenticity and
constructed kernel equivalence are future necessary work, not existing results.

The outer envelope binds the exact NEW transitive source closure (new modules,
every actually imported frozen metric/field/dependency file), full actual fit
report/proofs/config and unchanged inner forward capsule hash/identity. Discover
actual dependencies; do not assume a copied count such as five/nine/24. The
full report includes the actual builder/driver identities and NEW work records.
The generic inner forward count projection certifies forward-family completeness
only. A stripped bare inner field capsule remains loadable by the old API and
does not authenticate a block-GEMM trainer. New scientific entry/checker requires
the outer envelope; deployments need saved final predictor state/B nu/C alpha,
not Gram, backend fitting state, target RNA or new-case Gram fitting.

## 8. Necessary future constructed obligations and stopped receipt

No additional real card is designed or released. Before a future implementation
claims this construction computationally accepted, target the unresolved NEW
contracts with invented inputs only: independent explicit source permutation/
raw blocks versus (1)/(2); multiple cases per patient and unequal complete N;
signed asymmetric directed edges, duplicates/self/bad roster rejection; pack
boundaries including B=1 and final partial packs (separate prospective configs);
each sender frame exactly once; old-state identity across native reversal and
Adam-updated context; scalar/new Gram agreement within an independently computed
finite budget, including underflow/overflow and cancellation; same-leaf and
source frame digest/error qualifications; symmetry/factor/solve/radial-covector/
small-covector/outward-sign checks; unchanged all-B native gradients and genuine
W/S/U/Euclidean transaction/rollback; exact arrays/work/hash/opaque reservation
admission and deadline/late-return failures; NEW full report/schema/source/outer
tamper rejection and real invented fit/export/same+fresh-process H-only reload.
Reuse unchanged source evidence explicitly; do not rerun or relabel old contracts
as proof of the new arithmetic kernel. A finite comparison can disagree near a
branch threshold without implying real-arithmetic inequivalence; retain the
failure and qualify the finite algorithm rather than widen tolerances silently.

Actual work by this owner: text-only source/authority/mathematical packet reads;
two owned documentation writes; document JSON/bytes/SHA validation; one independent
read-only mathematical review. Zero production/test/canonical/index/Git edits,
imports/AST/compile/tests/scientific numerics/fits/original arrays/pixels/weights,
network/server/credentials/installs, actual card or environment job. Parent's
independent checks were neither polled nor mutated. Requested routine routing
is gpt-6.1-sol/ultra, no fallback and no hidden runtime attestation. Exact snapshot
input pins and this MD pin are in the JSON; the JSON's own SHA is reported in
the final stopped receipt outside its own bytes to avoid a self-hash cycle.
**ALLSTOP** after final document metadata verification.
