# Complete native-response energy adjoint and bounded replay

Status: INTERNAL MATHEMATICAL CONSTRUCTION; source UNIMPLEMENTED, execution ZERO.
Owner: /root/h25_native_energy_adjoint_math. Sole hub: V025
01a15ed2-39fb-7cd1-a890-cdd92261b90b. Requested critical routing:
gpt-6-astra/ultra, no fallback; dispatch is not hidden-runtime attestation.
Companion JSON records exact raw-byte input pins and selected/full reading.

## 1. Positive operation

Construct a complete native-risk backward that carries the ONE original all-B
response unit through every case, while freeing each case's energy graph before
building the next. The first implementation candidate, A, cuts the computation at
the scalar case energies: retain their small all-B sum/square-root tape, perform
the existing serial native backward, then replay one exact case-energy primitive
graph per scalar covector. The graph retention attributable to scale changes from
the sum of B case graphs to their maximum, plus one scalar per case.

The selected first source frontier is A1: scalar-cut replay with the FROZEN
tensor admission retained. It lowers the energy graph working set but does not
increase the set of B rosters admitted by that conservative resource bound.
Candidate B further exposes the sparse energy pullback as a sender-conditioned
Schur residual. Each sender needs a q-by-K sufficient quantity, obtained from all
its receivers; bounded sender/receiver chunks then transmit covectors through the
signed response coefficients, whole-case context and principal-polar charts.
This is a complete learning-operation construction, including the direct native
path. B's ideal algebra and its finite implementation obligations are stated
separately. A is the recommended first NEW source slice; B is an internally
specified optimization alternative, not a drop-in source-equivalence claim.

Standard reverse-mode graph cuts, recomputation, quadratic-form differentiation,
Schur complements and SPD-root Sylvester derivatives are foundations. The task
contribution is their complete composition into the existing H-to-native-count
learner with original all-B units, finite solve semantics, chart coupling and
bounded failure/transaction interfaces. There is no first-method/theorem claim.

## 2. Exact source findings and current boundary

Source symbols used below are pinned in the companion JSON.

* optimized learning.py:139-180 accumulates each complete native case, including
  its finite solve adjoint and row-block image replay, into one detached scalar
  nu leaf. It subsequently calls model.scale(prepared) with grad enabled and
  reverses that complete-B graph once.
* field operator.py:147-205 validates the exact declared B roster, sums each
  patient's ORIGINAL support count across all its cases, then accumulates
  reference_energy(effective K-width blocks)/(P*N_patient*K) in sorted case
  order. All S/U/context paths are connected.
* optimized operator.py:158-198 implements the reference value as one raw squared
  norm minus one Schur correction. It uses the original full-case nuisance Gram,
  Cholesky factor, sender index_add and cholesky_solve; it rejects unresolved
  finite cancellation/underflow. Its graph check rejects duplicate/self edges.
* field operator.py:182-184 explicitly rejects trainable nuisance. Inventory is
  also fixed, detached H-only state. N is not a learned response parameter in
  this source. prepare_H builds N from frozen descriptor stain and normalizes
  columns on the COMPLETE case. This is a checked source premise, not an
  assumption inferred from the name nuisance.
* field model.py:134-149 returns u=Fz, not just z. The existing native leaf cut
  therefore transmits both decoder-frame and response-frame derivatives. W is
  absent from scale. Whole-case context modulates NONSELF blocks only.
* v002 solver.py differentiates the actual finite nonzero-RHS PCG trace, including
  its differentiable preconditioner, with detached stopping decisions. The
  exactly zero-RHS branch has its separate qualified finite first-order adjoint.
  Replacing either by an ideal inverse derivative changes the implemented rule.
* tensor learning.py:54-106 builds ALL W/S/U proposals at the old state, before
  inherited AdamW.step; its U proof uses the complete native gradient and the
  original config.operator_learning_rate. The energy operation must fit inside
  this ordering.
* tensor metric.py:154-180,285-418 explicitly reserves the sum of B energy graphs
  plus opaque caller reservation. Its max-array check includes E*m*(m+3)
  receiver-nuisance gathers. This is known-payload admission, not measured RSS.

The hub advanced STATE to D314 during this read-only task. That canonical record
reports tensor computational intake complete (42 PASS and 1 host skip in its
43-method suite), 748 frozen authority entries including the earlier 705, and
20 actual-source/runtime pins retained. Those are ROOT's recorded results; this
agent did not inspect test artifacts, execute checks or independently re-audit
that frozen closure. All frozen source, actualv002 CLOSED7200.015s, no held truth,
no efficacy score/no retry, and server OFFLINE remain preserved. This packet
releases no source change, scientific card, final mainline or server activity.

## 3. Complete unchanged forward model and objective

Let s index complete B cases, p(s) their conservative patient groups, P the
number of B patients, n_s the original supports and N_p=sum_{s:p(s)=p} n_s.
Let D_p count observed native gene/support entries used by the original risk.
N_p and D_p serve different purposes and must not be interchanged. Let C be
morphotypes, m response channels, D shared molecular width, K local inverse
width, q=m+3. Chart parameters are S_c in R^{(D-K) x K}; U is the ONE flattened
unit-sphere vector of self/edge coefficients.
Every admitted B patient retains a positive D_p. A no-observation case in a
constructed example belongs to a patient with observations in another B case.

For fixed whole-case H-only inventories c_i, graph kernels k_ij,l and nuisance
N_i in R^{m x q}, the existing operations are

\[
 T_i=\sum_c c_{ic}S_c,\quad E_i=\begin{bmatrix}I_K\\T_i\end{bmatrix},\quad
 F_i=E_i(I_K+T_i^\top T_i)^{-1/2},
\]
\[
 t_s=1+\tfrac14\tanh(\bar c_s^\top w+b),\quad
 \bar c_s=n_s^{-1}\sum_i c_i,
\]
\[
 B^{raw}_{ii}=\sum_a c_{ia}U^{self}_a,\qquad
 B^{raw}_{ij}=t_s\sum_{a,b,l}c_{ia}c_{jb}k_{ij,l}U^{edge}_{abl},
 \qquad A_{ij}=B^{raw}_{ij}F_j .
\]

Each self and unique directed edge identifies one m-by-K effective block.
There is a SENDER frame on every nonself edge. Signed kernel/coefficient sums
are completed inside a block before squaring it. The zero response outside the
declared graph is structural, not an omitted fitted parameter.

Stack N vertically and define the FIXED reference precision
Q0=I-N(I+N^T N)^{-1}N^T. Its sole use here is the original response unit:

\[
 e_s=\operatorname{tr}(A_s^\top Q_{0s}A_s),\quad
 d_s=P N_{p(s)}K,\quad a_s=1/d_s,\quad
 T_B=\sum_{s\in B} e_s/d_s,\quad \nu=\sqrt{T_B}.
\]

The finite source divides by the integer d_s; storing a rounded reciprocal and
multiplying is NOT assumed numerically identical. It requires T_B>=1e-16 and
nu>=1e-8 without clamps. No per-case, per-chunk, held-case or observed-entry
normalizer replaces this B-global unit.

The learned inverse precision is a DIFFERENT object,
Q=Omega-Omega N(N^T Omega N+gamma I)^{-1}N^T Omega, with learned channel
weights, gamma and ridge rho. Write z_s=F_PCG(A_s/nu,r_s,Omega_s,N_s,rho,gamma)
for the exact admitted finite solver operation, including its actual branch.
Its ideal target equation is ((A/nu)^T Q(A/nu)+rho I)z=(A/nu)^T Qr; that
equation is explanatory, not the derivative substituted for finite PCG.

For the frozen private baseline d0, fixed count units c_B and c_R=c_B*s_Z,

\[
 u_i=F_i z_i,\qquad f_{ig}=\operatorname{ReLU}(d0_{ig}+c_R W_g u_i),
\]
\[
 L=\sum_{s\in B}\frac{1}{P D_{p(s)}}\sum_{(i,g)\in O_s}
       [(f_{ig}-y_{ig})/c_B]^2 .
\]

B RNA supervises this native observed-count loss and the existing training-only
teacher/atlas initialization. H&E, geometry and saved fit state are the new-H
inputs. The fitted operator is an effective predictive response, not identified
causal molecular signalling or absolute molecules.

## 4. Full loss covector, including the direct normalized-response path

At a fixed old state, let G_{s,ij} be the VJP of the ACTUAL finite native
computation with respect to the normalized block A_{ij}/nu, holding nu as an
independent scalar. It includes all finite solver/preconditioner paths. Let
kappa be the accumulated native derivative with respect to that same scalar.
The only use of nu in this source is response division, so in real arithmetic

\[
 \kappa=-\sum_{s,ij}\langle G_{s,ij},A_{s,ij}\rangle_F/\nu^2 .
\]

Implementation keeps the existing nu-leaf gradient; it does not replace the
source division pullback with a separately reduced expression.

For each case, H=I_q+sum_i N_i^T N_i and
M_j=sum_i N_i^T A_ij, including the self contribution and all edges with sender j.
Let Z_j=H^{-1}M_j. Then

\[
 e_s=\sum_{ij}\|A_{ij}\|_F^2-\sum_j\operatorname{tr}(M_j^\top H^{-1}M_j),
 \qquad \nabla_{A_{ij}}e_s=2(A_{ij}-N_iZ_j).
\]

Differentiating L through the original unit yields the COMPLETE block covector

\[
 \boxed{\quad C_{s,ij}=
       G_{s,ij}/\nu+(\kappa\,a_s/\nu)(A_{s,ij}-N_iZ_j)\quad}                 \tag{1}
\]

on every parameterized block. The first term is essential; the energy term alone
is not native learning. If the unchanged native backward already populated
parameter gradients, add only the second term through the response construction;
adding (1) again would double-count the direct path. The scalar energy upstream
is lambda_s=kappa/(2*nu*d_s); the factor of two belongs to the energy derivative.
For absent graph entries the dense derivative need not vanish, but their
Jacobian to the fixed sparse parameterization is zero; no new edges are created.

Three consequences supply useful constructed discriminators:

1. A B case with zero observed loss can still receive a scale-mediated S/U/context
   covector from another case's kappa. It must remain in B energy/denominators.
2. With context fixed, positive global scaling U->cU scales all A and nu equally.
   The ideal complete predictor is invariant, hence U^T grad_U L=0 on a smooth
   stable trace. The direct and scale radial terms cancel only when both are
   retained. Floating-point/source branches qualify the numerical check.
3. Reweighting by a case's own n_s when one patient has multiple cases changes
   the objective. Case permutation must preserve the declared finite ordering;
   it is not authorization to reorder sums silently.

### If nuisance were trainable

The existing field API rejects that situation. For a future explicitly changed
model, let A_{:j} stack all receiver blocks for sender j and R_{:j}=A_{:j}-NZ_j.
The real-algebra derivative would also contain

\[
 \nabla_N e_s=-2\sum_j R_{:j}Z_j^\top
       =-2\sum_j A_{:j}Z_j^\top+2N\sum_j Z_jZ_j^\top.                       \tag{2}
\]

This contains the H(N) derivative as well as M(N). The second term affects all
receivers even where A_ij=0. It can use a q-by-q accumulated sum_j Z_jZ_j^T and
sparse first-term contributions, without forming a dense response. A trainable
N would additionally receive the direct native Q/Omega/gamma path and its own
whole-case normalization/input VJP. It is invalid to freeze H in that extension.
No such extension is selected here; requires_grad/ancestry guards remain.

## 5. Candidate A: scalar-cut, source-primitive case replay

A scalar graph cut is sufficient to remove ALL-B graph retention without
rewriting Cholesky or the finite inverse. The new owned scale-capture operation
uses the exact original field scale value recipe and validation sequence:

1. BEFORE snapshots/optimizer or response work, admit the complete original B
   roster, each patient support total, every individual array and the transaction
   resource reservation. Validate model, prepared identities, nuisance and graph
   domains for ALL cases before evaluating any response. Keep the original
   source/bank/assay leases and hash/checkpoint guards.
2. In sorted energy-case order, compute original field_raw_blocks and
   reference_energy under no_grad for one case. Save only its detached scalar
   e_s (plus plain metadata) and free its numeric workspaces. Put a detached
   scalar leaf with this exact value into the original division/addition tape.
   Use the field recipe total=None/first-term then subsequent additions,
   followed by its original sqrt/domain checks. No torch.stack.sum substitution.
3. Use nu_value.detach().clone().requires_grad_(True) for the existing serial
   _residual_case calls in their original native case order. Preserve native loss
   blocking, solver reports, u-leaf reversal and image-tail replay. Accumulate
   all direct parameter gradients and the single kappa; require every solver
   and custom zero-RHS adjoint to complete.
4. Reverse the SMALL scalar sum/sqrt tape with kappa. This supplies one
   source-primitive scalar upstream lambda_s per recorded energy. This preserves
   the source division/sqrt pullback ordering instead of hand-replacing it by a
   rounded kappa/(2*nu*d_s) coefficient.
5. In a declared fixed replay order, recompute ONE complete case through the
   original field_raw_blocks and reference_energy WITH grad. Parameters,
   prepared inputs, flags and source identities must still be the old state.
   Require its detached energy to match the captured scalar under the declared
   deterministic replay policy. Reverse it with lambda_s, accumulating into
   existing S/U/context gradients; release all graph references before the next
   case. No response graph may enter receipts, lists, closures or proof objects.
6. Require all cases returned, all accumulated gradients finite, input guards
   unchanged, and one completed all-B energy-replay receipt before proposals.
   A missing case, failed derivative or late guard invalidates the transaction.

This is a cut-and-recompute reverse program, not case-independent normalization.
It retains O(number of B cases) scalar tape entries, O(parameter count) ordinary
gradient accumulation and one energy case graph. No energy-gradient vector is
stored per case. Do not skip a zero kappa, zero-energy case or zero block merely
as an optimization: source zero-versus-None gradient connectivity can affect
AdamW/weight decay, and the existing zero-operator native first-order branch may
have nonzero direct derivatives.

The new scale-capture wrapper must be shown to reproduce model.scale's value,
full roster/domain checks and guards on constructed inputs. It must not invoke
model.scale on a singleton prepared mapping. A strictly literal initial variant
can keep the old no_grad model.scale call and separately build the scalar tape;
that requires an EXTRA energy traversal and must charge it. A vetted capture
wrapper avoids this extra traversal: one energy value pass plus one energy
replay pass, as in the old value-plus-VJP schedule.

**Finite guarantee.** At fixed deterministic inputs and the same primitive
values, this recomputes the original case VJPs and original scalar VJPs. It
preserves the actual finite-PCG and custom principal-frame rules. Algebraic
chain-rule equivalence follows. Global parameter gradient additions may occur
in a different order from the autograd engine's complete-B traversal, and
backend grad/no_grad/replay paths can differ in rounding. Therefore no universal
bitwise parameter/update equality is promised. Do not describe the literal
derivative of a rounded floating-point map as a smooth mathematical derivative;
the reference is the implemented AD primitive convention at finite operands.
Replay mismatch fails explicitly, without changing the original value or
silently detaching the scale. Higher-order differentiation is unsupported,
consistent with the existing principal-frame primitive.

## 6. Candidate B: bounded sender/receiver Schur-response pullback

B preserves the complete case and complete B statistical units. Sender chunks
are computational partitions only. Choose positive sender capacity b_s and edge/
receiver capacity b_e before execution. Build or reuse a fixed stable sender
incidence index containing original edge IDs; charge O(n+e) index storage and
validation. An alternative repeated graph scan avoids this index but costs
O(ceil(n/b_s)*e) inspections and can lose badly.

For each case, compute the original whole-case context t_s and nuisance
H=I+N^T N and factor it once. For one sender chunk J:

1. Compute its exact chart frames F_j from the original inventories and S.
   Initialize M_j=N_j^T A_jj. Traverse all incoming-to-receiver/outgoing-from-
   sender edges with sender in J, using at most b_e edges per contraction.
   Add N_i^T A_ij into the corresponding M_j in a declared order. No partial
   receiver sum is treated as a completed M_j.
2. Once ALL receivers for J are included, solve H Z_J=M_J. Retain Z_J of shape
   b_s-by-q-by-K; no n-by-q-by-K sender table is required in this derivative
   phase. High-degree senders are processed through multiple receiver chunks.
3. Recompute self/edge effective A blocks in bounded chunks. Form the
   scale-only covector beta_s(A_ij-N_i Z_j), beta_s=kappa*a_s/nu, with all
   covector values detached. Reverse the block response construction with that
   covector, OR explicitly accumulate the raw/frame/context pullbacks below.
   Differentiating the covector itself in an inner product would add unwanted
   second derivative/product terms.
4. Finish the whole sender chunk before freeing Z_J; repeat until all senders,
   including isolated/self-only supports, are covered. Reverse all frame and
   context contributions exactly once per declared accumulation convention.

This algorithm gives the exact real-algebra gradient of the original sparse
reference energy for fixed nuisance. It does not approximate Q0 by a diagonal,
sample edges, discard cross-receiver terms or use the tensor-metric factors as
an energy surrogate. M_j must sum before its quadratic correction is taken:
sum_i ||N_i^T A_ij||^2 would discard the cross terms.

**Preserved-forward option B1.** Keep the original no_grad scale-value pass and
native finite solve; use B only for the scale pullback. This removes large
retained derivative graphs but the original per-case value workspaces, direct
native graph and finite inverse remain. It is not end-to-end constant memory.

**Fully streamed energy option B2.** Raw and Schur corrections can be accumulated
over sender chunks with the same ideal e_s and nu. Changing reduction grouping,
Cholesky/RHS batch shapes and raw-minus-correction order changes finite values
and possibly source cancellation admission. B2 therefore needs its own explicit
finite forward/adjoint contract and prospective comparison; it is not selected
as A's first implementation.

### Finite source AD versus the abbreviated analytic formula

Let L_H be the actual Cholesky factor, M the actual rounded RHS, and
Z=cholesky_solve(M,L_H). For fixed N, the source correction
sum(M*Z) has TWO M paths. With scalar energy upstream lambda, its conceptual
primitive reverse is

\[
 \bar M=-\lambda Z-\operatorname{solve}_{L_H}(\lambda M),\quad
 \bar A_{ij}=2\lambda A_{ij}+N_i\bar M_j .                                 \tag{3}
\]

In exact arithmetic (3) equals 2*lambda*(A-NZ). In finite arithmetic, replacing
the second solve by lambda*Z, moving lambda across a solve, changing RHS shape,
or changing index_add order need not reproduce the source primitive pullback.
The source's actual backward kernel must be the reference for a claimed finite
primitive implementation. Source Cholesky is fixed with respect to parameters
only because N is fixed; this reasoning fails for the trainable-N extension.

A useful intermediate alternative keeps a detached full-case A leaf, runs the
unchanged reference_energy and extracts its actual A VJP, then replays raw/frame
construction in chunks. It preserves the energy primitive reverse but retains
full-case A/covector/sender tables. Chunked raw contractions still require a
finite accumulation contract. This trades less new algebra for less memory gain.

For a *specified stored* SPD matrix H_hat, an actual solve residual r=H_hat Z-M
implies ||Z-H_hat^{-1}M|| <= ||r||/lambda_min(H_hat) in exact arithmetic. Multiplying
by ||N_i|| and the scale upstream gives a conditional contribution bound for
the A covector. This does not bound H_hat-H, streamed M error, frame/raw
contraction rounding, native-PCG sensitivity or cancellation in e_s. No
backend-universal error/workspace certificate has been established here. A B
implementation must retain these qualifications and prove or discriminate its
chosen finite rule; it cannot silently call the abbreviated derivative an exact
replacement for A's original finite AD.

## 7. Complete chart, coefficient, context and decoder paths

For any combined effective-block covector C_ij in (1),

\[
 \bar B^{raw}_{ij}=C_{ij}F_j^\top,\qquad
 H^{response}_{F_j}=\sum_{i:(i,j)\ valid}(B^{raw}_{ij})^\top C_{ij}.
\]

Let delta_ig be the derivative of native risk with respect to the pre-ReLU
native mean, using the source zero derivative at its ReLU kink. Then
h_{u_i}=c_R sum_g delta_ig W_g^T,
grad_W_g=c_R sum_i delta_ig u_i^T, and
H^{decoder}_{F_i}=h_{u_i} z_i^T. Thus H_F is the SUM of response and decoder
contributions, while the finite solver also receives F_i^T h_{u_i} through z.
The source _residual_case already does this composition. A changes only the
scale path. A manual B integration must neither drop decoder H_F nor count it
twice. W has no scale derivative but its native decoder gradient remains full.

For chart reversal, let R_i=(I+T_i^T T_i)^{1/2}, J_i=R_i^{-1}, E_i=[I;T_i],
F_i=E_i J_i. For frame covector H_i solve

\[
 R_i X_i+X_i R_i=\operatorname{sym}(F_i^\top H_i J_i),\quad
 \bar E_i=H_iJ_i-2E_iX_i,\quad
 \bar S_c=\sum_i c_{ic}(\bar E_i)_{\text{lower }D-K\text{ rows}} .            \tag{4}
\]

Use the ACTUAL principal-root primitive from atlas.py: it saves basis/roots and
uses eigenvalue SUMS in the Sylvester solve, not eigenvector derivatives or a
QR/Cholesky substitute frame. Repeated spectra and S=0 are included by (4).
Exact denominators are >=2; finite domain checks remain necessary. It is
first-order only. A uses the identical whole-case primitive; B's bounded frame
batches must declare possible backend rounding changes.

Write raw block covectors as V_ij. The source coefficient ordering gives
grad_Uself_a=sum_i c_ia V_ii and
grad_Uedge_abl=sum_{i!=j} t_s c_ia c_jb k_ij,l V_ij. Accumulate into the original
flattened order, not a channel/feature permutation mistaken for source layout.
The context scalar adjoint is

\[
 \bar t_s=\sum_{i\ne j}\langle V_{ij},
          \sum_{a,b,l}c_{ia}c_{jb}k_{ij,l}U^{edge}_{abl}\rangle_F,
\quad
 (\bar w,\bar b)_s=\tfrac14(1-\tanh^2(\bar c_s^\top w+b))\bar t_s(\bar c_s,1).
\]

Context is computed from the WHOLE case, never a sender/receiver chunk mean.
The same context participates in the direct native and scale terms. Learned
reader/background/image-tail, omega_raw, gamma_raw and rho_raw retain their
original direct native derivatives and AdamW update; reference scale adds no
omega/gamma/rho derivative because Q0 is fixed. B nuisance is H-only and fixed;
no target-derived teacher, count depth or new-H normalizer enters deployment.

## 8. Full learner, transactions and saved deployment

Retain the original finite schedule and units:

1. B-only panel/assay preparation and H inventory; independent private direct
   warm fit and freeze.
2. Existing field initialization (rank-D dictionary, bounded S atlas with
   K-coordinate refreshed B teachers, fixed s_Z/c_R) through its pinned API;
   existing U-only initializer with detached S/context and all-B unit. The
   earlier normalized quadratic initializer remains a SEPARATE Uinit option.
   This packet changes native-joint reversal, not that initializer.
3. At each native-joint old state, obtain complete gradients with A (or a future
   explicitly admitted B). No optimizer/manifold value mutation occurs until
   every case, energy replay and native adjoint has completed.
4. If composing with tensor geometry, call its unchanged current-response
   builder on the complete old U covector. Its two factor solves and global
   sphere KKT proposal use ONLY eta=config.operator_learning_rate. Compute
   W's tangent/positive-diagonal-QR and S's original per-chart ball proposals
   from that same old state. Full-metric or ordinary sphere steps remain
   separate declared comparison options; the energy pullback does not select a
   metric, tune eta or add Adam moments to W/S/U.
5. Apply the original Euclidean AdamW step and the cached manifold proposals.
   Validate finite state and the original complete new-state B risk, source
   checkpoint and prepared guards. Publish the energy and geometry proofs ONLY
   after the transaction commits. There is no combined joint/finite-step
   descent theorem: source risk verification checks validity, not improvement.
6. Recompute final B nu and risk at the final fitted state; bind nu to S/U/context,
   preparation, field spec and B ancestry. Seal C predictions before C targets,
   fit the existing one scalar alpha, and persist a complete own outer result.

Reuse the original snapshot/rollback scope: parameters, buffers, old gradients,
requires_grad flags, module modes, optimizer state and Python/NumPy/Torch/CUDA RNG
as applicable. Snapshot/resource admission precedes allocation. Evolving gradient
buffers are not part of the *unchanged-parameter* replay fingerprint; they are
bound once complete in the final gradient/proposal proof. Saved scalar energies,
nu, kappa, lambda_s and plain identities are private to one transaction.

Failures before or after the last case, incomplete zero-RHS backward, stale
inputs, scalar replay mismatch, nonfinite covectors, allocation/deadline failure,
proposal/verification/persistence failure remain incomplete. Restore the entire
transaction and retain attempted/returned counts and original error cause.
The failure event must use failure_phase rather than colliding with Ledger.event's
phase argument. Do not expose a completed proof from a rolled-back proposal.

New-H deployment is the SAME fitted computation: prepare the complete lawful H
case, recompute its local frames and whole-case context, use the SAVED final B
nu in the finite K inverse, decode W F z, then d0+alpha*(f-d0). Gene subsets are
output slicing after complete-case context/solve. Deployment needs neither B
teachers, energy tapes, metric factors, native gradients, C targets nor held RNA.

An implementation needs its OWN source closure, stage IDs and full fit/adjoint
receipt. A compact field-compatible forward state can reuse the underlying
numeric model only through an explicit provenance projection; do not relabel a
new trainer as an executed old field/tensor trainer or fabricate old stage proofs.
Preserve original baseline, count units, W/S/U, response/precision/image weights,
preparation, image recipe, final nu/alpha and original source/assay ancestry.
Training receipts additionally bind replay recipe/order, energy/case IDs,
nu/kappa/scalar-upstream records, complete gradient identity, nested geometry
proof, resource policy, source closure and commit/rollback outcome.

## 9. Useful memory/work change and losing regimes

Let V_s be the original no-grad energy workspace, E_s the retained energy graph,
and C_s the native finite-PCG/image-bridge graph for case s. Keep prepared
H/nuisance/graph for ALL B, model/engine, gradients, optimizer/snapshot buffers,
bank reserves and proof payload in a common static budget M0. Then the scale
phase changes from sum_s E_s to max_s E_s+O(|B|) for A. A phase-aware total must
still include max_s C_s, max_s V_s, and metric/proposal phases; opaque allocator,
kernel, autograd and hash/copy reservations remain explicit.

The original graph carries known terms of orders
n_s*(mD+DK+mK+qK+K^2) and
e_s*(C^2+3mD+DK+qK+mq), in addition to graph metadata and primitive saves.
These are shape explanations, not a universal byte peak formula. A's benefit
grows with several substantial B cases. One dominant case, one B case, or a
native PCG/image/snapshot peak larger than scale can leave total peak unchanged.

For B's DERIVATIVE phase, new working shapes can be bounded by
q^2 + b_s*(qK+DK+K^2) +
b_e*(C^2+3mD+DK+mK+mq+qK), plus original parameters/gradients and incidence
index. Explicit pullbacks can additionally require a b_s-by-D-by-K frame
covector and a parameter-size temporary; count them, not just the output blocks.
Repeated block-level native helpers that run complete validation/hashing are
not constant-time. Use one enclosing validated immutable lease and cheap
version/entry/exit checks only where the original guard semantics are preserved.

A's captured-scalar implementation makes the same two major B energy traversals
as the old backward; it changes peak retention and scheduling, not the asymptotic
arithmetic. The literal old-value-plus-extra-capture alternative has three.
B needs at least accumulation and replay traversals for sender contributions,
one H factor per case, O(n q^2 K) RHS solves and O((n+e)m q K) nuisance products,
plus staged raw contractions, frames, VJPs and original native finite inverse.
Small chunks can increase solves, guard overhead and kernel launch/packing cost.
Large C,D or dense degree can make raw contraction/index costs dominant.

The accepted tensor build_tensor_proposal calls its own frozen
preflight_tensor_resources unconditionally. Its _inherited_bytes continues to
use SUM_N/SUM_E for all B energy graphs even if the caller performed serial
energy replay. A1 therefore keeps this exact admission and its own additional
scalar-tape/proof reservation; both are checked before optimizer construction
or transaction snapshots. It can claim a smaller actual retained graph working
set, subject to implementation verification, but cannot claim newly admitted
larger B cases or a larger accepted resource envelope. All prepared H tables,
model/engine/bank state, snapshots and native case graphs remain resident or
otherwise budgeted as before. A builder's later repeated preflight is retained
and charged; do not monkeypatch it, its byte estimator or its proof.

An eventual A2 resource-admission extension would need an OWN admission,
resource/proof schema and tensor driver that invokes audited shared arithmetic
helpers under their source pins. Its new liveness bound must separately retain
all static/gradient/snapshot/prepared payload, the maximum per-case energy
graph/value work, the maximum native case graph, O(number of cases) scalar
tape, actual tensor/proposal phases and positive opaque reserves. It cannot
merely change n_total/e_total to maxima in the old proof or copy/relabel the
five-file frozen package. That interface and its finite resource evidence are
a distinct future source task; A2 is not selected or implemented by this packet.

Do not lower tensor preflight's existing sum-based reservation merely because
this packet derives a max-based schedule. A NEW liveness accounting and array
inventory must cover the exact selected source path. In particular a preserved
original value pass still allocates E*m*q and E*q*K; B's bounded derivative
cannot justify lowering the whole-fit max-array bound while those calls remain.
Retain positive opaque reservation and an external owned-process resource cap;
cooperative deadlines cannot interrupt an opaque kernel immediately.

No timing/RSS improvement has been measured for A/B. This construction does not
claim to cure the old 7200.015-second job or its direct/eco stages, cold input
validation, image work, initialization, complete-case solve or C sealing costs.
There is no accuracy, transfer, full-slide or clinical benefit yet.

## 10. Internal challenges, repairs and next discriminating obligations

The internal revisions are part of this one construction:

| Challenged shortcut | Completed repair |
| --- | --- |
| Reverse only energy | Equation (1) includes direct A/nu; existing native backward remains authoritative. |
| Normalize each case/chunk | One scalar tape with original patient N_p and local K, all B cases included. |
| Sum edge nuisance energies | Accumulate whole sender M_j before its Schur solve/quadratic. |
| Freeze S because energy is U-centric | Frame adjoint combines response and decoder; principal-root VJP retained. |
| Infer N fixed by convention | Source guard verified; equation (2) records the missing derivative if that premise changes. |
| Replace Cholesky reverse by 2Z without qualification | Equation (3), source-primitive A and explicit B finite-contract alternatives. |
| Claim bounded whole learner from energy blocks | Separate original value/native/metric/static/opaque peaks; unchanged full-case limits retained. |
| Update context before the energy replay or metric | Complete old-state backward and ALL proposals precede Adam and commit. |
| Omit zero gradients or failed last-case work | Preserve connectivity, finite branch semantics, transaction rollback and attempted/returned receipts. |

Recommended NEW slice after hub intake: native_response_energy_replay_v001
with an owned capture/replay scalar operator and complete native-joint wrapper,
resource contract and own persistence/proof interface. The frozen optimized,
field, full-metric and tensor packages remain unchanged. Scope A1 first; B does
not enter through an undocumented performance switch. This names a concrete
next source operation, not authorization from this worker to write source.

The concrete A1 boundary can be a small owned energy operator plus an owned
native-joint orchestrator and strict outer receipt, reusing existing primitives:

* capture_scale_tape(model, prepared_B, limits, ledger, deadline) validates
  complete B and returns exact scalar nu, per-case scalar leaves, original
  denominator/order records and an unchanged-parameter/input fingerprint.
  It retains no response graph and accepts no singleton replacement B mapping.
* native_backward_replay(...) invokes the original _residual_case for each
  native case with ONE shared native nu leaf, separate from the scalar tape.
  It obtains kappa, reverses the small scalar tape, then invokes
  replay_scale_case_vjps(...) with the TRUE scalar seeds.
* joint_energy_replay(...) supplies that backward to the existing transaction
  primitive. It reuses the actual frozen tensor builder/proof validator and
  W/S projectors, forms all proposals before Adam, and emits only its OWN
  stage/proof ID after commit. The frozen joint_tensor_metric function cannot
  be reused wholesale because it closes over the old native_backward; global
  function replacement/monkeypatching is excluded.
* The owned full-fit wrapper reuses warm/teacher/Uinit/calibration primitives
  with their actual contracts, then seals an EnergyReplayFitResult with its
  complete own source closure and declared compact forward-state projection.
  There is no requirement to copy the accepted five-file tensor package.
  Strict own persistence/provenance is part of completion, not an old capsule
  name applied to new execution.

The replay receipt records scalar-tape recipe, captured energies, scalar
upstreams, exact B/order/denominators, all attempted/returned case VJPs, source
and unchanged-parameter/input identities, native/zero-RHS completion, final
covector identity, resource policy A1_FROZEN_SUM_ADMISSION, extra replay reserve
and transaction outcome. Mathematical formulas alone do not authenticate it.

Minimal constructed obligations, grouped by distinct unresolved mechanism:

* **All-B scalar/gradient law:** at least three unequal cases from two patients,
  two cases sharing a patient, signed edges and a case with no observed native
  entries. Compare original value/direct-plus-global-VJP to A for nu, full
  S/U/context/W and Euclidean gradients; exercise nonzero kappa and radial
  cancellation. Preserve original primitive/reference and disclose finite
  accumulation differences; include a negative per-case-denominator control.
* **Coupled field/finite branches:** nonzero S, repeated chart spectra/S=0,
  nonzero self and edge contributions, uneven whole-case inventories, and
  native zero-RHS/zero-operator, ReLU-kink and failed-adjoint paths. Detect loss
  of decoder-S, sender-frame or context-mean paths. The ordinary finite PCG
  comparison must include its preconditioner derivative.
* **Replay and transaction:** mutate a parameter/prepared/source identity between
  capture and replay, fail the last energy case, force deadline/verification
  failure, and compare exact rollback state plus retained failure cause. Check
  complete old-state proposals, original eta, zero-versus-None connectivity and
  no proof publication on rollback; one matched complete update is enough.
* **Retention/admission:** an instrumented invented graph-lifetime sentinel must
  show at most one replay case graph live, with only scalar tape persisted.
  Preflight must reject a per-array receiver-nuisance violation before snapshot
  or native work. Count energy passes/replays/guards/blocks/solver work; payload
  accounting is distinct from observed process peak.
* **Owned deployment roundtrip:** one finite invented public fit or reused
  same-version unaffected evidence plus the changed transaction/persistence
  path; own full receipt, fresh-process H-only restore and output subsets, final
  B binding, no teacher/metric/tape dependency. Source identity and outer
  provenance must distinguish this learner from its frozen components.

If B is later chosen, add only its unresolved block law: adversarial shared
senders across receiver chunks, multiple sender/edge capacities including one,
zero nuisance columns, signed cancellations, duplicate-edge rejection, actual
Cholesky primitive versus (3), and finite near-threshold failure. Compare full
and block covectors at S/U/context, not just energy. A small analytic dense
oracle is a constructed check of equations, not scientific efficacy.

These obligations have NOT been executed by this agent. No count of proposed
obligations is a PASS count. Mature the finite source and learning interfaces
internally, then let the hub plan ONE grouped prospective real comparison when
needed under continuing authority. Old negative outcomes and closed cards are
not retried. Final scientific mainline remains user-owned.

## 11. Handoff

Two files only: this MD and native_energy_adjoint_v001.json. No source/test,
canonical/index, Git, raw data, pixels, weights, server, runtime or historical
agent/chat was touched. Text inspection, raw-byte hashing and these new text
writes are the only work in this scope. The JSON distinguishes selected reading
from whole-file pins; hashing unread parts does not imply they were read.

On delivery this writer is PERMANENT_ALLSTOP. The hub owns integration and any
future NEW source scope; no automatic source/card/server release follows.
