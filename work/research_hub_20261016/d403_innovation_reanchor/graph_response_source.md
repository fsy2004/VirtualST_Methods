# Exact graph response source handoff

Status: OPEN_CONSTRUCTION, authored source; no real data, images, weights, encoder
forward, fitting, pilot or scientific validation executed by this source owner.
Scope: new `src/virtualst/native_image_learning/graph_response.py` only. V037 owns
canonical records, integration, initialization, tests, finite fit/query/persistence
and Git. Existing amplitude-operation/test modifications were left untouched.

## Changed operation and actual API

The latest graph-supported section of `formation_operator_reconstruction.md`
supersedes its dense all-pairs proposal. GraphResponseModel is a standalone
alternative to the occupancy/configuration decoder. It uses the actual supplied
ImageEvidenceEncoder instance, or the public guarded constructor with its config.
There is no random-tail qualification or initialization bypass. Config roundtrip
uses model_from_config; role casting uses encoder32_context64_v1. Clean original14
binding, finite-J fitting, fitting-only scaler, terminal transactions and saved
query schema remain root's integration responsibility.

`native_design(context, first=0, last=None)` returns raw positive f[N,Gblock]. The
finite scalar calibrator consumes f[...,None]. `shape_from_context` returns a
GraphResponseOutput with raw_response=f, probability=f/A, amplitude=A=sum_U f,
and the same original context object. `shapes(scene,scaler,...)` invokes the actual
encoder first. No ShapeOutput gene-shared basis is fabricated. Consumer predictions
are c_g*f_ig, equivalently c_g*A_g*p_ig. Any fitted global RMS construction must
preserve this raw response and its derivatives rather than discarding A.

Local features concatenate unit_features, native_features, native_second_moment
and native_geometry_features. Shared summary concatenates full_summary,
capture_summary and summary_features. The latter includes duplicate moment
information in actual contexts; this deliberate redundancy preserves every direct
existing field/gradient path even in independent-field checks. No context value is
detached. The original encoder and complete full-U context are retained.

The canonical undirected graph becomes both directed orientations plus exactly
one self edge at EVERY receiver, sorted by source index. No neighbor selection or
sampling occurs. Supplied edge weights remain part of the original encoder's
context; the new integral follows the specified unweighted neighborhood mean and
learned pair softmax, without a second edge-weight multiplier. Coordinates are
fixed relative coordinates divided by the declared coordinate_scale, never a
physical interaction radius. Graph/scene identity is retained by the original
EncodedScene and config graph_recipe_id; root must bind actual geometry/source
identity in the saved evidence contract rather than treating this recipe string
as a content hash.

Write local features as l_i, complete summary as s, gene embedding e_g. The source
implements shared linear maps and tanh hidden conditioning:

    v_j=Cv*tanh(V(l_j)), k_j=K(l_j), m_i=mean_{j in N(i)} v_j
    u_i=R([l_i,s]), z_g=E(e_g)
    q_ig=Cq*tanh(Q(tanh(u_i+z_g)))
    eta_ig=Ceta*tanh(B(tanh(u_i+M(m_i)+z_g)))
    a_ijg=C*tanh(<tanh(Ra(l_i)+Ea(e_g)),k_j>/sqrt(d)
                 + <[tanh(delta_x),tanh(delta_y),log1p(||delta||^2)],D(e_g)>)
    t_g=clamp(response_gate_g,0,1)
    r_ijg=softplus(eta_ig+t_g*<q_ig,v_j-m_i>/sqrt(d))
    w_ijg=softmax_N(i)(a_ijg), f_ig=sum_N(i) w_ijg*r_ijg

The gate map is an explicit bounded parameterization, not clipping of raw output.
Its initial value is .5; finite gate=0 gives exactly f=softplus(eta), independent
of scores/source dispersion. PyTorch's clamp tie convention applies at gate0/1.
Floating nonpositive or nonfinite f fails without a response floor. Numerically
lost positivity remains an explicit finite-construction failure.

Root's independent reconstruction identified that bounding scores alone permits
raw f to increase while c shrinks, evading a coefficient-ridge cost. The repaired
operator explicitly bounds v, q and eta via the model maps above, with saved
value_bound=Cv, query_bound=Cq and eta_bound=Ceta. Define
L=Ceta+2*sqrt(message_rank)*Cq*Cv. Then every response logit lies in [-L,L] because
the neighborhood mean stays in the value box, and the weighted mean obeys
softplus(-L)<=f<=softplus(L). This closes the unbounded f-up/c-down escape within
this model; it does not establish biological scale identification or identical
regularization to another parameterization. Defaults Cv=Cq=1,Ceta=8,rank8 give
L=13.65685424949238. Config rejects L>30. response_envelope() exposes the explicit
mathematical bounds. Full scene amplitudes remain A=sum_U f, between N times the
same bounds. No raw response clipping, normalization-only design or hidden
regularizer is introduced. These finite bounds restrict the model class and can
lose a law whose response contrast exceeds the admitted range; a later different
bound is a different prospectively declared model configuration.

## Finite work and gradients

Receiver and gene blocks evaluate all true fixed edges. A padded sorted adjacency
rectangle permits tensor contractions; padding is masked from the mean and
softmax. Each block has a checked conservative scalar activation envelope. No
full E*G response array is retained; all canonical N*G output is retained, subject
to max_native_values. max_pair_visits bounds true edge/gene evaluations per design
call, not the complete fit or replay budget. Every additional producer/calibration
pass is charged separately by accumulating work counters. Root must admit the
full finite fitting budget prospectively.

Nonreentrant checkpoints recompute complete identical blocks at backward using
the same parameters; early-stop replay is disabled so counters charge full work.
All neighbor means and global summaries remain in autograd. Repeated-sender gather
uses a custom fixed-order adjoint: stable sort, fixed segment sums, unique-index
copy, avoiding repeated-destination CUDA floating atomic scatter-add within this
producer. These adjoint sums remain differentiable. The existing encoder has its
own numerical/backend contract; no cross-device bitwise claim is made here.

For R receiver rows, maximum padded degree D, C genes, message rank d, hidden h:
forward message work is O(R*D*C*d + R*C*h), with global/source projection once per
design call. True graph work is O(E_directed_self*G*d); actual padded work can be
larger and is explicitly counted. Gather adjoints additionally stable-sort the
R*D sender slots and sum segments for each value/key gather in each replayed
block, with CPU count-transfer overhead. Python graph build stores O(N+E) indices
and copies fixed topology to CPU once per design call. Checkpointed activation
memory is bounded by the block envelope plus full encoder/context, N*d source
projections, N*G outputs and retained topology/checkpoint references. No measured
peak memory, exact kernel time or complete MAC estimate is claimed.

Counters distinguish response_blocks/replay_blocks, true_pair_visits and
replay_true_pair_visits, and padded_pair_visits/replay_padded_pair_visits. The
"padded" counters count ALL rectangular slots (including true edges); excess
padding work equals padded minus true. neighborhood_value_visits charges every
block's mean/value reads, including repeats across gene blocks. Encoder counters
are returned separately. Counters count attempted blocks even if later failure
prevents design completion. Calibration/backward/transaction accounting belongs
to the root consumer and must include both ordinary and replay counts.

## Foundation, equivalence and losing scope

Lineage is the full local formation_operator_reconstruction.md record, with its
reported original Methods reading: Kim et al. Attentive Neural Processes
https://arxiv.org/html/1901.05761 and Gilmer et al. Neural Message Passing for
Quantum Chemistry https://arxiv.org/html/1704.01212. This source owner read the
record and actual encoder/native_contextual source; it did not independently
re-read those primary papers. Query-conditioned aggregation and nonlinear
edge messages are known foundations. The strongest same-information graph
gene-query attention control with these same a/r maps is algebraically identical.
This is not a new attention primitive, universal expressivity result, molecular
state identification or established biological mechanism.

First/second-moment-matched neighborhoods separate the specified pooled
functional, not every current encoder. A richer shared encoder/moment expansion
can distinguish them and is a necessary strong practical comparator. Distant
region identity outside fixed graph support and indistinguishable global summary
remains a genuine losing case. Gate0 removes Jensen effects when pooled summaries
suffice; it cannot recover absent remote identity. A prospective two-hop closure
would change the declared graph and requires its own edge/budget admission.

## Narrow checks and remaining consumer

Source AST parsing passed. A scalar invented calculation for the exact proposed
equal-first/second-moment pair gives f_A-f_B=0.004323845854104613; setting t=0 gives
the common softplus(0) value. This checks only that scalar functional and nesting.
It did not execute this module, the tensor operator, its gradient/checkpoint,
encoder, finite calibrator or saved predictor. Root owns those relevant checks.
Authored source and these elementary checks do not establish scientific maturity,
prediction gain, capacity advantage or pilot release. Server remains OFFLINE.
