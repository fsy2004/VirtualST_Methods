# Molecular observable measures for VirtualST

Current constructive frontier, 2026-10-24. Molecular foundation and perturbation
models supply a reusable **family of molecular observables**; an H&E model learns
their native-support mixing measure. This can predict basal expression and query
how the same inferred mixture would express a different molecular response.
Scientific efficacy and response validity remain UNKNOWN. The single module is a
constructed mechanism prototype; one frozen two-fit discriminator has run. No
molecular weights or real data were loaded.
The existing stagewise learner remains a reusable baseline, not the final method.

## Useful operation and why it is worth constructing

Ordinary VirtualST learns a finite vector of gene outputs. A model predicting one
average molecular latent and then running a nonlinear decoder discards mixture
information: E[D(T_p(S))|H] generally differs from D(T_p(E[S|H])). Mixed native
supports can have the same average basal state and different responses. We learn
an H-conditioned measure and integrate the requested molecular observable against
it. A gene or intervention becomes a query to a shared state representation.

The immediate useful dimensions are a smaller molecularly structured expression
head, transfer to genes present in the molecular bank but absent from the paired
training panel, and conditional response-scenario maps using a legitimate
response operator. These are concrete proposed capabilities; none has measured
real-tissue utility yet. A failed finite fit would diagnose its representation,
bank, supervision or optimization rather than reject the direction. Familiar
factorization, mixture learning and perturbation models are foundations to use
and improve, not reasons to discard it.

## Primary learning and the change transferred

The source trace below records fresh reading rather than treating metadata as a
full Methods read. CPA encodes molecular observations, adds dose-scaled condition
embeddings, and decodes. CellCap explicitly makes response amplitude depend on
basal state. CellOT fits a transport map between molecular distributions. scGPT's
perturbation interface reads basal gene values and perturbation flags. These
operations establish useful molecular response machinery, but their molecular
input must be replaced by a learned H-only bridge for this task.

The mathematical transfer is conditional expectation of **observable functions**,
not just conditional expectation of a latent coordinate. Song et al.'s conditional
mean embedding is a source of this view. A positive finite measure is chosen here
instead of its unrestricted signed empirical coefficients, because native counts
and response profiles have a positive mixture interpretation.

## Construction A: image-conditioned molecular measure

Let H_i contain fixed lawful image and scene-context descriptors for native support
i. The current prototype reuses `FixedFeatures` identity and preprocessing. There
is no trainable scene mean, input RNA or held calibration at deployment. A later
image-tail adapter can replace the small network without changing the operator.

Choose K molecular reference states, full bank gene set G*, and finite query set
P containing basal query 0. For state k, define

    B_p[k,g] = E_ref[D_g(T_p(S)) | S in state k],   B_p >= 0.

The expectation is computed **after** the molecular operator/decoder. D may be
an expression decoder calibrated using actual molecular reference measurements;
T_0 is identity. For a response query, T_p must come from a model trained or
validated against the corresponding perturbation data. A generic masked-expression
foundation model or an arbitrary latent direction is not automatically such a
response model. An encoder can supply molecular state geometry while measured
reference expression supplies B_0. That is a valid foundation-informed bank; its
actual source must be named rather than calling a hand-written matrix pretrained.

All B values use one fixed, recorded scale. One convenient convention normalizes
basal reference profiles to a declared common molecular total and uses the same
scale for the corresponding response profiles. If both conditions are separately
normalized to the same total, the query is a composition redistribution at fixed
reference mass, not a prediction of total transcription or proliferation. Bank
column calibration across assays is an explicit transfer assumption. State-wise
scaling is fixed before fitting; learning arbitrary rescalings of both a and B
would leave their product uninterpretable.

For x_i = standardize_F(H_i), train

    t_i = tanh(x_i U + u),
    a_i = softplus(t_i V + v),
    h_p(i,g) = sum_k a_ik B_p[k,g].

The coefficients are **unnormalized nonnegative expected captured masses**, not
cell probabilities or identified cell counts. We do not factor E[total times
composition | H] into E[total|H] E[composition|H]. Variable native support size,
visible density and morphology can change a. Physical cell interpretation would
require additional measurement assumptions. The fitted sum is the operative
quantity.

For observed fitting counts Y and mask M, use the existing equal-reported-group
native risk, with all slides of group d sharing N_d:

    L(theta) = 1/2 sum_(d,i,g:M) (h_0(i,g)-Y_dig)^2/(D N_d)
               + rho/2 ||theta||^2.

Missing entries are selected out before subtraction; zero counts remain observed.
No response target is invented. The ordinary basal fit estimates a from paired
H and native expression because the observed columns of B_0 constrain a. When
these columns separate the molecular states and morphology predicts their masses,
the same a can evaluate new bank observables. This supplies a direct trainable
bridge to p=0 expression, rather than an auxiliary representation with no native
calibration.

For complete-batch residual R_ig = w_ig(h_0-Y)_ig on observed entries and zero
elsewhere, the implementation uses

    G_a = R B_0,observed^T,
    G_logits = G_a sigmoid(logits),
    G_V = t^T G_logits;  G_v = sum_i G_logits,
    G_U = x^T [(G_logits V^T) * (1-t^2)];  G_u = row sum,

and adds rho theta once. Finite Adam uses this complete gradient. Every tenth
step, initialization and the last step evaluate actual raw risk; minimum raw risk
selects the retained state, earlier ties winning. The default finite configuration
is hidden=8, steps=300, learning_rate=.03, seed=0, ridge=1e-6, with values recorded
by the caller before the small discriminator. No claim of global optimization is
made. The single prototype does not copy the grouped driver or fit transaction
machinery; a real comparison would reuse rather than recreate those components.

Deployment computes H amplitudes once, then multiplies by B_p for each requested
query/gene. New-gene prediction means a gene already in the bank, not an arbitrary
unrepresented gene. Unknown genes are NaN. The small artifact contains image
scaler/order/recipe, amplitude-network parameters, bank profiles/query/state/gene
IDs, units/source ID and configuration. It contains no inference RNA, hidden
calibration step or copied foundation weights. The future large-bank adapter can
replace embedded profiles with an immutable content reference; this tiny prototype
persists its small numerical bank for reproducibility.

## Initial response-aware compression and its repair target

Reference molecular states should not be merged solely because their basal latent
means are similar. Form a feature for each state from standardized B_0 and the
standardized response differences {B_p-B_0}, weighting the latter by sqrt(gamma).
Deterministic farthest-point representatives and nearest-center assignment define
K compact groups. Within each group, average the already decoded B_p profiles.
This was the initial `compress_bank` operation. gamma=0 is the matched basal-only
compression, not a separate incomparable architecture.

Compression preserves a response mode if it keeps states with different molecular
responses distinct. It can improve query fidelity at the same state budget, while
introducing a bias if the H-conditioned within-group state distribution differs
from the bank's equal-reference weighting. This is a tractable design tradeoff to
learn from, not a universal guarantee. A next refinement would learn coreset
weights from fitting-boundary image predictability or use response-observable
singular directions; neither is silently included in this first implementation.

Basal h_0=aB_0 is a known positive fixed-dictionary factorization. Deconvolution
methods infer coefficients from query RNA; here the coefficients are amortized
from H and frozen at query time. D353 already used positive amplitudes and gene
programs. The proposed useful increment is the response-indexed molecular bank,
the response-preserving compression, and integrating each response over an
image-conditioned mass measure. Positivity or a new name alone supplies no claim
of novelty. The direct stagewise model is an appropriate native-count comparator;
its architecture is not weakened to manufacture a gain.

## Internal revisions and an alternative worth developing

**R0 — one molecular latent.** Predict z(H) and decode D(T_p(z)). This is cheap but
loses higher conditional moments. Example S in {-1,0,1}: a point at 0 and a half
mixture at -1/+1 have identical E[S]=0, while E[S^2] is 0 versus 1. A nonlinear
response can distinguish them. A mean-latent model cannot reconstruct that
distinction merely by becoming more precise about E[S].

**R1 — positive state mixture.** Predict a distribution over states and average
their decoded responses. This repairs the order of operations. It still loses
native amplitude if normalized weights are used alone.

**R2 — unnormalized measure and native fitting.** Predict a directly. This removes
the unjustified total/composition factorization and learns raw native scale from
F. It makes basal prediction a complete supervised operation.

**R3 — response-aware coreset.** Preserve variation relevant to molecular queries
while keeping K small. Basal-only compression can erase response distinctions even
when its basal reconstruction is accurate. The equal-weight cluster approximation
is explicit and can itself lose; constructive iteration should replace its
responsible assumption if that happens.

**R4 — avoid an unearned teacher theorem.** One could train an RNA teacher to
estimate response observables and distill them into H. But E[E[r(S)|Y]|H] need not
equal E[r(S)|H]. Such teaching is legitimate as a biased auxiliary objective, or
under stated sufficiency assumptions, not as an automatic tower-property proof.
The first implementation therefore learns a through the basal native likelihood
surrogate directly. If actual paired state/response annotations become available,
they can supervise observable moments without changing deployment inputs.

**Construction B — molecular response metric for image learning.** A different
complete path can use the same molecular bank without constraining the deployed
expression head to its positive cone. Let C contain reference response contrasts
or decoder directional derivatives in gene space. For a support's observed panel,
define P=C_M(C_M^T C_M+lambda I)^(-1)C_M^T. Train the ordinary positive image head
f_theta using

    L_B = 1/2 sum_d,i (f-Y)_M^T [I+kappa P_i] (f-Y)_M/(D N_d).

Its output covector is [I+kappa P_i](f-Y)_M/(D N_d); ordinary full backprop learns
the image representation. C and masks are fixed inside F. This emphasizes
molecularly response-relevant expression combinations, while native raw risk
chooses the checkpoint. No RNA teacher or intervention input appears at query;
the final output is a normal native expression head. The proposed gain is more
sample-efficient morphology learning of coordinated molecular changes. It can
lose if the response directions are noisy, mismatched or uninformative in H.
This is output-metric transfer, related to multivariate regression and task-aware
representation learning, not a claim to infer perturbation outcomes. It remains
a coherent alternative, not a mandatory extra module in Construction A.

## What can lose and what should change next

If distinct states have identical observed B_0 rows and different B_p rows, basal
counts alone do not identify their response mixing. Morphology may contain a cue,
but an unsupervised response coordinate has no reason to attach that cue to the
correct molecular state. Add valid paired molecular supervision, change the
observed gene panel, or restrict the response functional to supported directions;
do not present a model-selected latent solution as causal truth.

If the atlas misses the relevant state or its capture profile differs, the fixed
cone can bias p=0 expression. A response-bank update from legitimate reference
measurements, an image-predictable adaptive basis, or Construction B is a direct
repair. If the small optimizer fails to approach a known representable solution,
fix parameterization/initialization or use a shallow convex amplitude model before
spending on a large real screen. If the molecular response itself is incorrect,
better image fitting cannot rescue that query. These are useful mechanism
questions; none makes one finite failure a verdict on molecular grounding.

## One small decisive discriminator

Use a tiny explicit molecular state bank with a nonlinear query and identifiable
basal profiles. Generate native mixtures whose H covariates resolve state mass,
fit on basal counts only, and hold out mixture combinations plus one bank gene.
Compare the learned measure with mean-latent plug-in using the same learned
amplitudes, and a same-sized direct native predictor. Give the direct predictor
the same known molecular linear readout through the inverse identifiable basal
matrix; it can tie or win. Report basal held MSE and nonlinear-query MSE without
requiring an improvement. Include the affine-query control, where the
expectation/plug-in gap should vanish when the latent expectation is correctly
known, and the basal-alias construction, where the response is underdetermined.
The script uses two states, 24 training supports, 17 unseen H supports and two
250-step fits with hidden=8, learning_rate=.03, seed=17, ridge=1e-6. Compression is
implemented but is not exercised by this two-state discriminator; its comparative
value remains a next mechanism question. These are linked conditions of one
mechanism discriminator, not a broad new verification suite.

The test is allowed to show no learning gain or a losing regime. A positive signal
would establish that this finite operation learns and preserves the constructed
query information, not that molecular foundation grounding helps real tissue.
After that signal the next useful step is a small existing-data panel-transfer
test with a real molecular bank, not an immediate broad checklist or benchmark.
No weights/downloads/server or real-data run is authorized by this document.

## First constructed outcome and next algorithm iteration

Root ran the single discriminator once at source
`04bb1a5e12bd8c9aa9e480a67743a90924f6a223`; exit0, measured wall1.9762976s.
Authoritative saved evidence is
`work/research_hub_20261016/molecular_native_measure/constructed_discriminator/run01/`
(`result.json`, `predictions.npz`, `stdout.txt`). The result was reread for this
update; no code, seed, cap or fitting change followed it.

| Held constructed quantity | Molecular measure | Matched comparison |
|---|---:|---:|
| Basal native MSE | 1.1806448679445072e-5 | direct:9.374706222737805e-6 |
| Response MSE | 1.5254678403721076e-4 | direct+known operator:1.7719891586159115e-4 |
| Response MSE, same learned amplitudes | 1.5254678403721076e-4 | pooled-state decoding:2.504678435707793 |
| Bank gene absent from fitting panel, MSE | 1.5388817650715827e-5 | no new-gene comparator in this check |

The measure lost basal accuracy to the direct head, while its response error was
slightly lower than the strong direct-plus-known-operator control. The much larger
pooled-state error demonstrates the intended nonlinear aggregation distinction
under the supplied molecular law. It does not demonstrate that a positive
mixture parameterization is generally better: the direct head plus the same
known operator was already strong and produced no negative inferred amplitudes
in this case. The exact square witness was1 versus0 and the affine control agreed.
The retained basal-alias case admitted response1 or4 at identical basal counts.
These findings support keeping observable expectation and improving its learning
bridge; they neither establish real molecular-foundation benefit nor reject
molecular grounding because the current native head lost.

The next constructive operation is **joint basal/response coreset learning**.
The present two-state invertible basal bank gives the direct model an exact
linear route to all query outputs. Its central unsolved question is therefore
which information a compact bank should preserve, rather than another seed or
longer fit. For a richer reference bank and a fixed smaller K, construct centers
using basal-profile error plus response-observable error, with the same normalized
coordinate scale and fixed prototype budget. Average decoded responses within
each center as now, and learn the H amplitudes against the resulting basal bank.
Compare this response-aware compression to basal-only compression and the strong
direct-plus-operator route. A useful gain would be retention of nonlinear query
information at comparable basal approximation/learning error; a basal degradation
would motivate an image-predictable observable basis or Construction B's response
metric, not a larger generic validation queue.

This was the algorithm design target after D367, not a second run. That version of
`compress_bank` was an equal-weight reference coreset and remained untested. Its
next internal revision uses the bank's actual reference weights and exposes
the basal/response tradeoff before fitting H; there is no reason to assume equal
reference weight matches every native mixture. No real bank or pretrained
foundation was evaluated, and no causal response claim follows from this run.

## Current complete iteration: weighted quantization and a basal-exact bridge

The post-D367 operation is implemented in the same module; its first small
discriminator is recorded below. It changes both the compressed information and the native
learning bridge. There is no new source package or revision-specific clone.

**R5 — optimize the compression objective.** Let rho_j>0 be declared reference
state masses, normalized to sum1; these are actual construction weights in the
next invented bank, not estimated clinical prevalence. Let b_j be the basal
profile, r_j the concatenated response contrasts. Standardize each coordinate by
its rho-weighted standard deviation and divide each block by the square root of
its dimension. Near-zero coordinates are omitted numerically. Optimize

    J(c,C) = sum_j rho_j (||S_b(b_j-C_b,c(j))||²
                           + gamma ||S_r(r_j-C_r,c(j))||²).

The derivative for a fixed cell is2 sum_(j:c(j)=k)rho_j(C_k-z_j), giving its weighted
mean. For fixed centers each state goes to its nearest center. Weighted
farthest-point initialization starts from the largest-mass state; up to30
assignment/centroid updates retain the minimum evaluated J, earlier ties winning.
An empty center splits a non-singleton cell deterministically. This is a finite
local solution of a specified rate/distortion problem, not a global optimum.
Each output query centroid averages the already decoded B_p with the same rho.
`return_info=True` exposes assignment, cluster masses, weights, distortion and
iteration history so compression error can be separated from H learning.

The weighted centroid/partition operation comes directly from least-squares
quantization. Its role here is to allocate a fixed molecular-state budget to
basal and response observables. Merely appending a weight parameter to the old
one-pass partition would not have minimized this objective. A reference-optimal
partition can still lose for a native mixture concentrated at a within-cluster
extreme; the small discriminator retains that case without another fit.

**R6 — keep native learning outside the compressed cone.** A compressed positive
dictionary can bias basal counts, as the first run's native loss motivated us to
investigate. Learn a direct positive native model d(H) on fitting genes G_F and
freeze it. Separately learn a(H) with the original legitimate observed native
objective R(a C_0,G_F,Y). Both use finite complete gradients and recorded schedules.
There is no fictitious response label or shared hidden gradient. Reusing exactly
the fitted direct model makes the following basal equality operational, not a
claim that two independently optimized networks happen to train equally well.

On the full reference bank, compute the weighted linear readout

    L_p = argmin_L sum_j rho_j ||B_0[j,G_F] L - B_p[j,:]||²,
    E_p = C_p - C_0[:,G_F] L_p,
    q_p(H) = d(H) L_p + a(H) E_p,
    prediction_p(H) = max(q_p(H),0) elementwise.

The minimum-norm solve uses a pseudoinverse with rcond=1e-10. For basal fitted
columns set L_0[:,G_F]=I and E_0[:,G_F]=0 exactly. Consequently prediction_0,G_F=d
for every H, independently of compressed-head training. There are two paid image
networks, not a free improvement in capacity or cost; the discriminator shares
one direct fit across compression arms and accounts for each amplitude fit.

The molecular head supplies only the part of the compressed observable absent
from the direct linear readout. E can be signed; q is not a positive-mixture
measure. The final nonnegative projection supplies count semantics, and
`predict_raw` permits reporting how often it clips. Basal fitted genes are already
positive and unchanged. For new bank genes or responses, clipping can introduce
bias; neither latent mass semantics nor a causal guarantee is assigned to this
hybrid residual. The weighted projection is the same operator given to the
strong direct-only comparator, so the added response residual must earn its gain.

The a-head is trained by a real F count loss through C_0, not by the identically
zero basal bridge residual. Basal-null modes of C_0 remain underidentified. Its
query contribution is useful only insofar as state amplitudes learned from the
basal panel carry the residual observable. In a full-rank invertible two-state
bank with all response observables linear in observed basal columns, E vanishes
and the bridge reduces to direct+known operator. This is the intended honest
limiting case, not a reason to drop the construction.

**R7 — optional residual-aware allocation.** `projection_genes=G_F` replaces r_j
in the compression geometry by B_p[j]-B_0[j,G_F]L_p. It allocates states to query
information the direct branch does not already explain. Full response contrasts
remain the default for the first compression comparison; residual-aware allocation
is a complete implemented alternative, not an unreported extra search arm.

Mairal et al.'s task-driven dictionary formulation motivates choosing a dictionary
for its downstream output rather than input reconstruction alone. Their elastic-net
active-set derivative is not copied into this prototype: discrete weighted
quantization is fixed before ordinary native network fits, avoiding a new
differentiated inner solver. A future learned H-predictable quantizer remains a
substantive possible iteration if reference distortion and learned query error
disagree.

Deployment uses the saved direct model, compressed amplitude model, L_p and E_p;
no full reference-state inference or RNA input runs per H query. A bridge artifact
is a small directory with direct.npz, measure.npz and bridge.npz (projection,
correction, rho and source ID). `assemble_bridge` performs no fitting;
`fit_observable_bridge` fits two models or only a when a direct model is supplied.
All foundational weights remain external. The artifact is a lean trusted-local
prototype, not a new production persistence framework.

The prespecified single independent discriminator used12 reference states compressed to
K=3, declared nonuniform rho,32 training and23 unseen native supports. It fits
weighted basal-only, weighted joint and equal-reference joint amplitude models
plus one shared direct model (250 steps each). It separately reports reference
distortion, oracle cluster-summed amplitudes, learned queries, the basal-exact
bridge, direct+same operator and within-cluster mixture shift. No winner is
required; no real bank, biological effect or material resource is claimed.

## Compression outcome and the next learning-bridge iteration

Root executed the single four-fit discriminator at source
`304ee8a4ab04c8b8db6f8e341bbb2b162765afe9`, exit0, wall2.1176336s.
Evidence: `work/research_hub_20261016/molecular_native_measure/compression_discriminator/run01/`
contains result.json, predictions.npz, stdout.txt and execution.json. This update
read the saved result; no source, seed, cap or run changed. D367 remains separate.

| Constructed result | Weighted basal | Weighted joint | Equal-reference joint |
|---|---:|---:|---:|
| Common-rho joint reference distortion | .98378524 | .51053828 | .93775174 |
| Oracle mass response MSE | .05259038 | .00381491 | .01910025 |
| Learned measure response MSE | .08046822 | .02744941 | .10675719 |
| Basal-exact bridge response MSE | .00719445 | .00610293 | .02841450 |

The strong direct+same-operator response MSE was .00679189. Weighted joint
compression therefore retained useful query information in this known law, and
its bridge improved response error while preserving exactly the shared direct
native MSE .0003870760553928414. Every bridge's maximum native difference was0;
raw response negative-entry count was0, so clipping did not explain this result.
The weighted-joint standalone measure native MSE was .00030239417671349393.
These are finite constructed outcomes, not real tissue or pretrained molecular
benefit.

The tradeoff remains visible: oracle basal MSE was .00367816 for weighted joint
versus .00170410 for weighted basal. Reference geometry and the query mixture
distribution are different objects. The joint model's learned-versus-oracle
response MSE was .02214234, while oracle response MSE was only .00381491. Errors
do not add because their cross term can be negative. This gap cannot yet be
assigned exclusively to optimization: basal fitting against an approximate
cluster dictionary can deliberately change amplitudes away from the actual
cluster sums to compensate for within-cluster basal distortion. For the worst
concentrated state, even weighted joint compression had response MSE .74086644.
Reference-weighted compression gain and conditional-mixture loss both survive.

The post-compression constructive target was a **basal-recoverable response dictionary**.
Current quantization evaluates an oracle cluster membership, but deployment must
infer coefficients through basal expression. Align the reference objective with
that inference: for each reference state j, obtain a regularized positive basal
code a*(b_j;C_0), then optimize response reconstruction

    sum_j rho_j [||a*(b_j;C_0) C_0-b_j||²
                  + gamma ||a*(b_j;C_0) C_p-B_p[j]||²].

Keep the same state budget and the frozen direct basal branch. Unlike merely
increasing training steps, this changes which compressed response states can be
recovered from the information available to the image learner. One internally
developable route is a small strongly regularized code solve plus task-driven
dictionary updates using the previously read active-set derivatives; another is
a fixed observable projection with response directions weighted by basal
recoverability. The derivative/finite solver and query state must be completed
before choosing a new check. Neither route may treat true reference cluster
membership as available on query H.

If the reference-only basal codes already fail to recover query observables, the
responsible repair is the bank/representation or additional legitimate molecular
supervision. If reference codes succeed but H fitting fails, code-target teaching
or image-predictable observable coordinates directly address the remaining
learning bridge. This is one focused mechanism question, not a broad guard or
benchmark queue. A real-bank feasibility step would need an existing licensed
basal reference with compatible genes/units and a separately justified response
operator; no ready bank, weights, download or real-data execution is assumed.

## Current R8-R10: recoverable scenarios and a molecular dynamical supplier

**R8 — learn from native reference mixtures.** An oracle cluster sum is not a
basal-recoverable code. A nonlinear code inferred from an isolated cell also need
not commute with native aggregation. Instead supply explicit reference mass rows
A_lj>=0 and sampling weights omega_l>0. Construct X_l=A_l B_0,G_F and
Y_lp=A_l B_p. The molecular intervention acts on each state before these mixtures
are formed. Mass sampling is part of the reference law: a softmax composition
multiplied by an explicit positive total is used in the small discriminator;
neither total nor composition is estimated from held RNA.

Fit L_p by weighted least squares on these **mixture** pairs. Standardize X with
the same omega; train a K-dimensional signed observable code

    z_l=tanh(standardize(X_l) U+u),
    g_p(X_l)=X_l L_p + [z_l V+v]_p,
    loss=1/2 sum_l omega_l ||g(X_l)-Y_l||²/(P G)+rho||theta||²/2.

The linear output starts at zero, so the unchanged weighted-linear operator is
an evaluated initial option. The residual covector is omega_l(g-Y)/(PG), followed
by ordinary linear and tanh derivatives as in Construction A (without softplus
at the residual output). Finite Adam and minimum scheduled raw reference error
select the state. Basal fitted columns are forced exactly to X, with zero
residual derivative. The tiny prototype uses the existing Config and exposes
`fit_recoverable_operator`, `RecoverableOperator` and `RecoveredModel`.

The same frozen direct H model provides d(H). Query=max(g_p(d(H)),0), with raw
values exposed for clipping diagnostics. This is explicitly a **reference-mixture
scenario conditional on the supplied predicted basal profile**. Nonlinear
g_p(E[X|H]) is generally not E[g_p(X)|H]; no tower-property or H-conditional response
expectation claim is made. Reference mixture training fixes the per-cell/native
aggregation mismatch, not the remaining uncertainty about X given H. The useful
capability is a nonlinear molecular scenario operator attached to a calibrated
native image predictor. The pure-state-trained operator and mixture-trained
linear readout are strong, informative controls.

A future expectation-target extension would infer a distribution over basal X
from H or teach H the reference-defined observable targets on permissible fitting
RNA, then average g over that distribution. Such supervision has its own noise
and transport assumptions; it is not silently present here. Exact basal aliases
with different responses remain indistinguishable to g.

**R9 — replace a lookup-table interpretation with regulatory intervention
dynamics.** Let x_s>0 be the basal molecular state, W[target,regulator] a supplied
regulatory matrix, d>0 molecular decay rates and m_p>=0 intervention multipliers
on gene production. Define state-specific basal production offset

    b_s=softplus_inverse(d*x_s)-W log(1+x_s),
    dx/dt=m_p*softplus(b_s+W log(1+x))-d*x,  x(0)=x_s.

At m=1, x_s is exactly stationary. m_g=0 blocks production of gene g; inhibition
and overproduction alter its multiplier. Effects propagate through W, so dose,
elapsed time, indirect response and combinations become computable queries rather
than unrelated dictionary labels. Euler steps

    x_(t+1)=(1-dt*d)*x_t+dt*m_p*softplus(b_s+W log(1+x_t))

preserve nonnegativity for dt*max(d)<=1. A sufficient contraction condition is
max_g m_g sum_j |W_gj|/d_g<1; the prototype does not require or claim it for every
supplied W. It runs only the declared finite steps and returns B_p[s]=x_T.
`regulatory_response_bank` implements this operation before native mixing. These
are regulatory-production scenarios on a fixed expression scale, not absolute
molecule or viability predictions.

W, d and intervention semantics require a legitimate molecular source. Basal
expression alone cannot identify their dynamics. An external learning route uses
observed perturbation/time responses with a fixed regulatory support, minimizes
their masked response loss, and differentiates the complete finite recurrence.
For any parameter theta, S_(t+1)=J_t S_t+partial_theta F_t, including the derivative
of the basal-anchoring offset b_s. Here

    J_t=diag(1-dt*d)+dt diag(m_p sigmoid(v_t)) W diag(1/(1+x_t)).

Time-resolved perturbation supervision, not an H-only gene correlation, supplies
that learning signal. This external dynamics fit is specified but not implemented
or claimed executed. The current generator receives explicit constructed
parameters; no molecular foundation weights or inferred biological GRN is faked.
Foundation representations can constrain regulatory support or state context,
while measured perturbations fit the actual operator.

**R10 — response closure as a next complete paradigm.** Peer EDMD reading suggests
lifting cell states to observables psi so intervention/time propagation satisfies
psi(T_p(s)) approximately psi(s)K_p. Then native mixture expectations propagate
linearly: E[psi(T_p(S))]=E[psi(S)]K_p, with approximation error measured on the
reference law. Train K_p on molecular before/after pairs and learn H expectations
of basal-recoverable psi. Composed time/dose queries would reuse operators rather
than evaluate each reference cell. Closure, recoverability and positivity trade
off; the current R8 scenario operator supplies a practical intermediate operation,
not proof of a closed H-observable dynamical system. This path remains open
alongside improved dictionary learning, with no final mainline selection.

The executed recoverability check predeclared64 mixture reference rows versus64 scaled pure
rows, two250-step K=3 operator fits, and one250-step shared direct H fit. Assess
true-basal input separately from H-predicted basal input; preserve the same-mixture
linear control and an exact alias losing case. The actual dynamics generator is
available for a tiny no-fit illustration only; the first recoverability result
must not be called an inferred-regulatory-network result. Save operator scaler,
signed parameters, L_p, query/gene order and source/config; an H artifact includes
that operator and its frozen direct model. No RNA enters deployment.

## Recoverability outcome: the remaining error is on the H side

Root ran the single frozen recoverability discriminator at
`cede50b3998187cfc09825084ff8b8a4689a0ff8`, exit0, wall1.333029s. Saved evidence is
`work/research_hub_20261016/molecular_native_measure/recoverable_discriminator/run01/`.
This update read result.json before any further source change.

| Response MSE | True basal input | H-predicted basal input |
|---|---:|---:|
| Same-mixture linear | 1.6868354996074029e-6 | .015440995198805978 |
| Mixture-trained nonlinear | 1.9536019012412153e-6 | .015432118743338387 |
| Scaled-pure-state nonlinear | .11534347511459557 | .14439589464841368 |

There is no material nonlinear advantage over the strong same-mixture linear
operator in this construction; its true-basal error was worse. The pure-reference
failure supports matching native mixture support, not superiority over that
linear control. Native output remained exactly the shared direct result,
MSE .00015846429503528896, and clipping affected no response entries. The
mixture operator's H-versus-true-basal response MSE was .01533119740711707: the
useful repair target is H prediction in response-sensitive directions, not a
further redundant response decoder. These errors are not an additive decomposition.

The no-fit regulatory witness executed the supplied production/decay model:
intervene-before-mixture versus pooled/reanchored MSE .0006845982888144081,
identity change0, zero-regulation commutation difference2.220446049250313e-16.
The pooled case recomputed its basal equilibrium offset, so the gap combines
anchoring and nonlinear propagation, not a pure same-operator Jensen proof.
This is an actual constructed molecular operation, not evidence of inferred
regulation or biological intervention accuracy. The alias witness remains a
losing case: identical basal inputs cannot reveal distinct response mixtures.

## Current R11: molecular susceptibility shapes H learning

The latest outcome locates a consequential error: a nearly adequate reference
response operator amplifies small native H errors. Complete the earlier response
metric alternative at the actual H learner. Freeze an already fitted anchor
d_0(H), molecular response g_p, and their input gene order. Compute its **raw-output**
Jacobian at the H-only anchor, J_i=partial g_p/partial x evaluated at d_0(H_i), and

    s=mean_F trace(J_i J_i^T)/G,
    M_i=I+kappa J_i J_i^T/s,  kappa=1.

Use s=1 if s<=1e-12; zero sensitivity then yields the identity metric. For the
current linear g(x)=xL, J=L exactly. The nonlinear available derivative is
L+diag(1/scale) U diag(1-tanh²) V_p. It differentiates raw scenario output, not the
piecewise clipped count query; clipping is reported when actual queries are
scored. A regulatory trajectory sensitivity could later supply J, but the next
check uses the empirically adequate same-mixture linear L, not a fitted GRN.

For each observed row-panel O_i, form e_i=f_theta(H_i)-Y_i only on O_i and minimize

    R_M=1/2 sum_i e_i^T M_i[O_i,O_i] e_i/(D N_group(i)),

plus one ridge penalty. Its prediction covector is
M_i[O_i,O_i]e_i/(D N_group(i)); the existing positive head's exact derivatives then
train H. In code, missing residual entries are initialized to zero, observed
values are subtracted, the matrix product runs, and unobserved covectors are
masked out. With partial panels this is the eligible submatrix loss, not the
full unobserved molecular query error.

For fixed fitted state M(H)>0, the unrestricted complete-observation population
minimizer remains E[Y|H]: conditioning on H makes the metric deterministic. This
is a target identity, not finite-sample independence of an anchor trained using
F labels or a proof of generalization. Evaluating a nonlinear J at observed Y
would instead create response-dependent weighting and need not preserve that
target. Our construction uses d_0(H), and never updates the metric while fitting.

All arms start from the same frozen baseline parameters/scaler and reset Adam
moments. The full M, diagonal(M), and identity objectives receive the same finite
250 additional steps. Keep minimum scheduled objective for each arm, with the
unchanged initial state included, while separately recording raw native risk.
The full metric tests cross-gene molecular directions; the diagonal control tests
whether simple marginal reweighting explains a gain. A native/response tradeoff
is an actual result rather than hidden by the old exact-output bridge. This is a
new learned native predictor, so it can improve or worsen basal accuracy.

The positive contribution is finite-capacity allocation of H prediction effort
to molecularly sensitive native errors, rather than another decoder of already
accurate basal values. For linear g, the added quadratic is exactly the squared
response error (f-Y)L scaled by s, with no invented treated-RNA label. Molecular
biology supplies the direction and strength of the error geometry; native F
counts still supply all H learning targets. The same geometry could transfer
state-specific regulatory susceptibilities when legitimately fitted dynamics
exist. No regulatory learning or real biological gain is claimed in this check.

`response_pullback_metric` returns the frozen metric and normalization;
`fit_metric_native` returns the existing ordinary Model and metric/raw history.
Prediction-only persistence needs just its usual H model, not J, M, training RNA
or a molecular model. The discriminator recomputes the baseline once because the
earlier run did not save parameters; it constructs the same-mixture linear
operator with zero optimizer updates. Total paid work is one250-step baseline
plus three250-step continuations, all fixed before outcomes. No seed/cap search,
nonlinear operator refit, generic suite or real-data run is added.

## Reconciliation with earlier project molecular mechanisms

Bounded first-level source/equation review before the recoverability run:

| Existing project object | Actual earlier operation | Current difference/reuse |
|---|---|---|
| `molecular_circuit.py` | Normalized hidden-tree prior, state-conditioned Poisson rates, exact masked evidence/posterior messages | Reuse the distinction between H-only prior and training RNA. Current reference-mixture response regression has no tree posterior or Poisson joint count law. |
| `molecular_field.py` | Image-conditioned molecular trees, native graph region hierarchy, separate teacher/student fitting and training-only RNA messages | Molecular teaching and image-conditioned states are already established here. Current targets are explicit reference-mixture intervention observables; the operator consumes predicted basal profiles and does not fit a patient RNA teacher. |
| `compiled_circuit.py` | Depth/degree tensor compilation of exact tree inference with differentiable message passes | A reusable implementation foundation if a future distributional H model needs it. Current finite regulatory time steps and small response network do not use or replace tree compilation. |
| `mean_preserving_circuit.py` | I-projected positive state rates preserve a separately fitted H-only mean; disjoint mean/dependence objectives | Protecting the mean is inherited. Current basal identity uses frozen direct outputs and zero residual fitted-gene columns; auxiliary information is response prediction rather than count dependence. |
| `balanced_program_circuit_20261016.md` | Two-margin information projection preserves gene means and each state's expected panel total; latent variation is compositional | Current unnormalized mixtures allow variable native mass. Production interventions may alter molecular totals; no two-margin or total-cancellation claim is reused. |
| `tissue_state_model_20261014.md` | H-conditioned monotone/skew tissue-state root, count-decoder-tied geometry and shared forward/adjoint solve; later frozen-base residual directions | CellOracle-inspired response and nonlinear state operators were already explored. Current production/decay dynamics acts on molecular reference states under explicit interventions, before mixtures; H inference uses a finite learned scenario operator, not a spatial implicit root. |

Thus molecular states, teaching, mean anchoring, positive programs, network response
and nonlinear operators are not newly invented concepts in this project. The
current changed computation is the intervention-before-mixture molecular supplier
plus native-mixture-trained recoverable observable code, evaluated at the frozen
H-predicted basal profile. Its potential gain is query recoverability and
dose/time response structure under a declared molecular law. Existing components
remain useful alternatives and controls; this comparison neither proves novelty
nor vetoes improving a familiar mechanism. Review scope was module contracts,
initial public APIs and the displayed first-level equations, not every historical
implementation, run or theorem.

## Source trace and reading limits

- CPA: Lotfollahi et al., 2023, DOI 10.15252/msb.202211517.
  [Primary paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10258562/) indexed
  Methods/Training equations inspected; full direct open was challenged.
  [Official code](https://raw.githubusercontent.com/facebookresearch/CPA/main/cpa/model.py),
  `compute_drug_embeddings_`, `predict`, `update`, lines310-459 freshly inspected.
  Transfer: condition addition followed by decoding; caller must still supply
  basal molecular expression in that original interface. No CPA reproduction.
- CellCap: Xu et al., bioRxiv 2024.03.14.585078 (the inspected version is a
  preprint). [Primary Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC10979976/),
  sections2.1,4.1,4.1.1-4.1.2 and4.1.6 indexed text read. Transfer: state-dependent
  response amplitude, explicit response programs, linear-decoder interpretation;
  its encoder is RNA-input. Full supplement and missing displayed equations not
  read; no stronger identifiability claim imported.
- CellOT: Bunne et al., 2023, DOI10.1038/s41592-023-01969-x. Prior local reading
  `literature/direction_discovery_20261012/adjacent_sources.jsonl` contains full-core
  reading coverage and limitations. [Official source](https://raw.githubusercontent.com/bunnech/cellot/main/cellot/models/cellot.py),
  lines94-139 freshly read: convex-potential transport losses and squared-distance
  evaluation. Transport on molecular data does not itself identify an H-to-RNA
  coupling. Publisher full text could not be freshly reopened.
- scGPT: Cui et al.,2024, DOI10.1038/s41592-024-02201-0.
  [Official generation source](https://raw.githubusercontent.com/bowang-lab/scGPT/main/scgpt/model/generation_model.py),
  forward lines192-224, `pred_perturb`271-321, affine expression decoder344-404
  freshly read. Molecular gene values and perturbation flags enter the operator;
  output can include explicit-zero sampling. No claim that this code alone gives
  calibrated native counts or unseen-intervention truth. Publisher open failed.
- scFoundation: Hao et al.,2024, DOI10.1038/s41592-024-02305-7.
  [Official README](https://github.com/biomap-research/scFoundation/blob/main/model/README.md)
  and [get_embedding.py](https://github.com/biomap-research/scFoundation/blob/main/model/get_embedding.py)
  indexed input/output/loading sections read. Gene alignment, normalization and
  read-depth tokens affect its interface; expression output is marked not
  recommended in inspected code. Use an encoder/state geometry plus measured
  profiles unless a decoder is independently justified; no weights loaded.
- Song, Huang, Smola, Fukumizu,2009,
  [Hilbert Space Embeddings of Conditional Distributions](https://icml.cc/2009/papers/538.pdf).
  Peer primary read: sections2-4, Eq2/Eq5/Definition3/Theorem5/Eq6; exact current
  peer note is integrated in this construction. Conditional observable expectation
  motivates the measure; empirical signed RKHS coefficients and their assumptions
  are not positivity or causal guarantees for this finite neural prototype.
- Lloyd,1982, *Least Squares Quantization in PCM*, IEEE IT28:129-137,
  [primary paper scan](https://pzs.dstu.dp.ua/ComputerGraphics/ic/bibl/lloyd-1982.pdf).
  Current reading: problem formulation and indexed pp130-131, sectionsIV-V,
  centroid/nearest partition equations; peer independently read these pages.
  The weighted discrete multivariate objective above is our direct adaptation of
  those least-squares conditions, not a novel quantizer theorem.
- Mairal, Bach, Ponce,2012, *Task-Driven Dictionary Learning*, TPAMI34:791-804,
  [author paper](https://www.di.ens.fr/~fbach/taskdriven_mairal2012.pdf).
  Fresh selected reading: section3.1-3.2, section4.1 Proposition1/Eqs16-17 and
  section4.2 Algorithm1. Transfer: representation optimized for a downstream task;
  its elastic-net active-set differentiation and assumptions are not asserted for
  the finite quantizer/network learner here. No experimental reproduction.
- CellOracle: Kamimoto et al.,2023, DOI10.1038/s41586-022-05688-9,
  [primary paper](https://www.nature.com/articles/s41586-022-05688-9), indexed GRN
  inference/signal-propagation Methods and Extended Data1 read; peer independently
  read PMC9946838. [Official oracle_core.py](https://raw.githubusercontent.com/morris-lab/CellOracle/master/celloracle/trajectory/oracle_core.py)
  `simulate_shift`/`__simulate_shift` lines595-788 inspected. It fits context-specific
  regulatory coefficients using molecular inputs and propagates perturbations;
  our positive production/decay recurrence is a proposed different dynamical
  parameterization, not a reproduction of that algorithm.
- RENGE: [primary paper](https://www.nature.com/articles/s42003-023-05594-4),2023,
  main methodological description and Fig1c indexed text read: time-indexed
  regulation-order propagation distinguishes direct/indirect effects. Only those
  sections were read; no full derivation or implementation reproduction claimed.
- Williams et al.,2015 EDMD, peer primary read pp1314-1316, section2.2/Eqs10-13:
  least-squares lifted observable transition K=G^+A. Current peer trace is in
  math_ai_transfer.md. Its molecular closure/recoverability application above is
  our construction, not an imported biological validation result.

Original source inspection is selective and not a full novelty audit. The earlier
State entry was abstract/README-only; no unseen State Methods claim is used.

Peer integration: `math_ai_transfer.md` independently supplied the conditional
observable view, explicit nonlinear-averaging witness, supervised image-predictable
observable compression, and scene/local alternative. Its strongest critique was
that a basal-null response direction cannot be learned just because H contains a
cue; the current native-only fit and losing example make that limitation concrete.
The direct-plus-known-operator control tests whether any gain comes from the
measure parameterization or merely the supplied molecular dictionary. Those
outcomes can guide a better construction rather than gatekeep the direction.
