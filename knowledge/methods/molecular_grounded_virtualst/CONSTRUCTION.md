# Molecular response geometry for native VirtualST

Current construction, 2026-10-24. The useful operation is to learn native expression
from H&E with an error geometry supplied by a molecular response model. Molecular
interventions are evaluated on reference states before native mixtures are formed;
a recoverable scenario operator connects basal native profiles to those response
observables; its sensitivity then changes which H prediction errors the finite
learner prioritizes. The latest small constructed comparison supports this last
learning operation beyond both ordinary and diagonal-weighted continuation.
Real-tissue utility, a legitimate pretrained molecular-bank benefit and causal
response accuracy remain UNKNOWN. Final scientific mainline/resources are user-owned.

This is one current mechanism, not a requirement to deploy every earlier prototype.
Implementation remains `src/virtualst/molecular_native_measure.py`. The code includes
reusable dictionary/bridge alternatives, but the current positive signal uses a
linear reference-mixture response operator and a molecular pullback metric on the
native H learner. No molecular weights, real data or server were used in these
constructed runs. The regulatory dynamics supplier is implemented and illustrated
with supplied parameters; it has not been fitted to biological perturbations.

## 1. Target, information and useful change

For reported group d, native support i and gene g, predict the expected observed
captured count from lawful image/geometry inputs. Let Y be native counts, M the
assay mask, O_d its observed entries and N_d=|O_d|. Multiple slides from one group
share N_d. The unweighted fitting risk is

    R(f)=1/2 sum_d sum_(i,g in O_d) (f_ig(H)-Y_dig)^2/(D N_d).

Observed zeros are observations. Missing entries are selected before subtraction;
NaN times zero is not masking. Reported groups are not automatically independent
patients. Native count units do not identify absolute molecules, cell abundance,
biological/technical decomposition or patient-specific intervention effects.

`FixedFeatures` supplies immutable image/context descriptors with explicit feature
order, base reference, native row identities and recipes. The image prefix and
scene context are external to this small module. Context is computed on its lawful
scene before row slicing, not recomputed from a query batch or RNA. Fitted scalers,
gene panel and any supervised source adaptation belong inside F. Deployment uses
H, saved fitted state and an optional named molecular query; held RNA, depth or
calibration is absent.

The consequential limitation identified by the last two constructed checks is
specific: a good molecular readout can amplify a small native H error in a few
coordinated gene directions. Adding a more flexible response decoder did not
materially improve the strong matched linear readout. The current correction
uses those molecular sensitivities while learning H, instead of merely applying
the response operator after a generic native fit.

A second useful dimension is an explicit response-scenario query attached to a
native expression prediction. The query is conditional on the supplied predicted
basal profile under a declared molecular reference mixture law. It is not silently
identified with the true conditional response expectation given H. The distinction
matters whenever the scenario function is nonlinear and H leaves basal uncertainty.

## 2. Molecular supplier: production, decay and intervention before mixture

A molecular bank has positive/zero profiles B_p[s,g], a finite basal state set s,
query IDs p, gene IDs, fixed units and a source identity. Abstractly,

    B_p[s,g]=E_ref[D_g(T_p(S)) | S belongs to reference state s],
    T_0=identity.

Evaluate the molecular operation and decoder before averaging a state's members.
A generic masked-expression foundation model is not automatically a calibrated
perturbation operator. An encoder can provide state geometry while actual reference
expression supplies basal profiles; a separately justified response model supplies
intervention profiles. State/reference definitions and provenance must be explicit.
A hand-written bank is a constructed law, never a pretrained foundation artifact.

The implemented mechanistic supplier uses positive basal reference x_s, regulatory
matrix W[target,regulator], decay rates d>0 and intervention multipliers m_p>=0 on
production. Anchor each basal state by

    b_s=softplus_inverse(d*x_s)-W log(1+x_s),
    dx/dt=m_p*softplus(b_s+W log(1+x))-d*x,  x(0)=x_s.

Thus m=1 leaves x_s stationary. Setting m_g=0 blocks production of gene g; other
multipliers express inhibition/overproduction. The same W propagates indirect
changes. Dose, time and simultaneous production changes are actual operations,
not unrelated labels added to a lookup table. They remain model-defined scenarios.

`regulatory_response_bank` computes the declared number of Euler updates,

    x_(t+1)=(1-dt*d)*x_t+dt*m_p*softplus(b_s+W log(1+x_t)),

with dt*max(d)<=1, preserving nonnegativity. Its finite output defines B_p. A
sufficient contraction condition is max_g m_g sum_j|W_gj|/d_g<1; the prototype does
not assume this holds for every supplied W or claim an equilibrium theorem for
all inputs. It checks finite trajectories, not biological stability. Separately
normalizing each condition to a common total would instead define composition
redistribution; that cannot be relabeled total transcription or viability.

W, d and the intervention meaning need molecular evidence. Basal expression alone
does not identify their dynamics. A complete external learning route is to fit
masked perturbation/time observations using a declared regulatory support and
backpropagate through the finite recurrence. For a parameter theta,

    S_(t+1)=J_t S_t+partial_theta F_t,
    J_t=diag(1-dt*d)
        +dt diag(m_p sigmoid(v_t)) W diag(1/(1+x_t)).

The derivative of the basal anchoring b_s must also be included. Molecular
perturbation/time supervision supplies this signal; H-only correlations do not.
This external fit is specified but not implemented or executed. Foundation
representations may constrain support or context, while measured perturbations
fit the operator. The currently executed witness used explicit constructed W/d.

## 3. Native-mixture reference law and recoverable response operator

Supply nonnegative reference mass rows A_ls and positive sampling weights omega_l.
Their totals and mixture compositions are declared, not inferred from held RNA.
For observed basal genes G_F, form

    X_l=A_l B_0[:,G_F],        Y_lp=A_l B_p.

Here intervention precedes mixture. The native reference sampling distribution is
part of the model: using isolated cells in place of relevant mixtures can change
the recovered map dramatically. Scale must be consistent across X, Y and the
captured-native target. Expected total times expected composition is not generally
the expected product; A represents their joint mass rather than separate factors.

Compute a weighted minimum-norm linear readout using pinv with rcond=1e-10:

    L_p=argmin_L sum_l omega_l ||X_l L-Y_lp||^2.

A finite nonlinear residual is available when the data justify it:

    z_l=tanh(standardize_ref(X_l) U+u),
    g_p(X_l)=X_l L_p+[z_l V+v]_p,
    L_ref=1/2 sum_l omega_l ||g(X_l)-Y_l||^2/(P G)
          +rho ||theta||^2/2.

The output residual starts at zero, so the strong weighted-linear solution is an
evaluated initial option. Basal fitted columns are forced exactly to X, with zero
residual derivative. Complete finite Adam gradients use prediction covector
omega_l(g-Y)/(PG), ordinary linear/tanh backprop and one ridge penalty. Initial,
every tenth and final steps are evaluated; minimum raw reference risk is retained,
earlier ties winning. `fit_recoverable_operator` returns the operator and history.
A steps=0 construction yields the actual weighted linear solution without an
optimizer update; it is still counted as reference construction work.

For frozen direct native prediction d(H), the scenario is max(g_p(d(H)),0).
`predict_raw` exposes the unclipped operation. A reference-perfect g does not imply
g_p(E[X|H])=E[g_p(X)|H]. The former is the implemented conditional scenario at a
predicted basal profile; the latter would require a distribution/moment extension
or valid observable supervision. An exact basal alias with different response
mixtures is irreducible for a basal-only input. Molecular-grounded scenarios can
still be useful while that uncertainty and their reference law remain explicit.

The recoverability check found essentially no benefit from nonlinear capacity over
the same-mixture linear solution. The current H-learning check therefore uses L,
not a newly tuned nonlinear decoder. A possible future response-closed observable
model would learn psi(T_p(s)) approximately psi(s)K_p on molecular transitions and
then propagate mixture expectations linearly. Basal recoverability, closure error
and positivity must be solved together before claiming such a dynamical H model.

## 4. Current learner: molecular response sensitivity changes H fitting

Fit a positive native anchor d_0(H) using the ordinary observed group risk. Freeze
its parameters/scaler and the molecular operator. For each fitting H row compute
the raw molecular Jacobian at the H-only anchor,

    J_i = partial g_p(x)/partial x evaluated at x=d_0(H_i),
    s = mean_F trace(J_i J_i^T)/G,
    M_i = I+kappa J_i J_i^T/s,        kappa=1.

Use s=1 when s<=1e-12. Zero susceptibility then gives the identity metric. For the
current linear operator J_i=L_p. For the available nonlinear operator,

    J_i=L_p+diag(1/scale) U diag(1-tanh^2) V_p.

This is the raw-output Jacobian, not the derivative of the final nonnegative
clipping. Query clipping is reported separately. The metric is computed once and
stays frozen. A regulatory recurrence sensitivity could supply a later J; the
current positive H-learning evidence uses the known mixture linear bank, not an
inferred regulatory network.

With observed gene subset O_i, minimize

    R_M(theta)=1/2 sum_i e_i^T M_i[O_i,O_i] e_i/(D N_group(i))
               +rho||theta||^2/2,
    e_i=f_theta(H_i)[O_i]-Y_i[O_i].

The prediction covector is M_i[O_i,O_i]e_i/(D N_group(i)). Implementation initializes
missing residuals to zero, subtracts only observed values, multiplies by the full
metric and masks unobserved covectors. This implements the eligible submatrix
objective. It does not pretend to know missing components of a full molecular
query residual. Observed zeros contribute normally; the penalty is applied once.

For fixed fitted state M(H)>0 and complete observation, the unrestricted population
minimizer remains E[Y|H]. Conditional on H the metric is deterministic, so the
usual quadratic conditional-mean argument holds. This is not finite-sample
independence of an anchor estimated from F labels, consistency of a finite neural
optimizer or proof of generalization. Evaluating a nonlinear J at observed Y
would make weighting response-dependent and can change that target; the current
construction deliberately evaluates at d_0(H).

The native positive head is

    h=tanh(xU+u),  f=softplus(hV+v),  x=standardize_F(H).

For output covector C, multiply by sigmoid(hV+v), then backpropagate through V and
tanh. Existing dictionary heads use f=aB_0 and first multiply C by B_0^T. Complete
row/group gradients are accumulated at one parameter state before Adam updates.
No detached trainable scene context or iterative head differentiation is used.

The matched comparison continues three copies of the exact same anchor parameters
and scaler with reset optimizer moments: identity, diagonal(M), and full M. Each
receives the same 250 additional updates and retains its minimum scheduled own
metric risk, with unchanged step0 included. Raw native risk is recorded separately.
This allows a native/response tradeoff rather than hiding one behind the earlier
exact-output bridge. Full versus diagonal tests coordinated gene sensitivity
beyond simple marginal reweighting. If diagonal were sufficient, that simpler
repair would be a useful result.

For a linear g, the additional quadratic is precisely ||(f-Y)L_p||^2/s. No treated
RNA label is invented: molecular information determines the geometry of the error,
and observed native F counts provide the H learning target. In finite capacity,
this can direct effort toward a small but consequential molecularly sensitive
native error. It is an improved training operation, not a claim of a new general
weighted-regression theorem or unprecedented use of a gene program.

## 5. Reusable alternatives, their role and honest costs

The same module retains an H-conditioned unnormalized positive measure

    a(H)=softplus(MLP(H)),     h_p(H)=a(H) B_p.

Its basal operation is known positive fixed-dictionary factorization; H amortizes
the coefficients rather than query RNA deconvolution. Actual raw native risk
trains a, and gene outputs available in the bank can be queried even when absent
from paired training. Unknown genes remain NaN. Fixed bank scales remove arbitrary
rescaling ambiguity; coefficients are predictive captured masses, not identified
cell counts. The response-before-mixture operation preserves information that a
single mean-latent plug-in can lose, but cannot invent unobserved response modes.

Weighted joint quantization compresses a richer reference bank at fixed K. With
positive declared rho_s, standardized basal b_s and response contrast r_s, it
minimizes

    sum_s rho_s [||b_s-C_b,c(s)||^2+gamma||r_s-C_r,c(s)||^2].

Nearest assignment and weighted centroids alternate for at most30 iterations,
retaining the best evaluated objective. Weighting, coordinate normalization and
empty-cell splitting are explicit. Every query centroid averages already decoded
profiles. This is classical least-squares quantization adapted to molecular
observables; it is a finite local solution, not a global optimality claim.
`projection_genes` can instead allocate capacity to response residuals unexplained
by basal linear readouts. Reference-optimal compression need not be optimal for
an H-conditioned mixture concentrated within a cluster.

The earlier basal-exact bridge is

    q_p=d(H)L_p+a(H)(C_p-C_0 L_p),    prediction=max(q_p,0).

Set basal fitted columns L_0=I and correction0, preserving the frozen direct output
exactly. The a-head receives a separate native count loss through C_0; it cannot
learn from an identically zero basal bridge residual. Correction terms are signed,
so the resulting query is not a pure positive measure. It costs two H networks.
In a full-rank two-state bank all response observables can reduce to the known
linear readout; that limiting case is retained as a strong control. This bridge
is an alternative for scenario queries, not the currently claimed H accuracy gain.

Earlier construction alternatives and losing regimes remain recoverable without
copying their complete text into this current file. Full derivations and outcome
tables are in Git at 078bc4b705b9514dfb820a25b5d017082f50ef7e (through weighted
compression), cede50b3998187cfc09825084ff8b8a4689a0ff8 (recoverability/dynamics), and
9f98fc0ca515cdb47be695ddc4b4d7c43e98eb74 (full accumulated R0-R11 record).
`construction.json` keeps exact source/run references. Prior art or a failed finite
configuration is an invitation to repair the responsible computation, not an
automatic veto; these candidates are not a locked scientific mainline.

## 6. Actual constructed evidence and its limits

Latest source: `9f98fc0ca515cdb47be695ddc4b4d7c43e98eb74`. Root executed one metric
discriminator, exit0, wall1.6068598s. Evidence directory:
`work/research_hub_20261016/molecular_native_measure/metric_discriminator/run01/`.
The result, predictions and small fitted states are retained. It used64 constructed
reference mixtures,32 fitting H rows,23 unseen H rows, a250-step anchor and three
250-step continuations:1000 Adam updates total. The reference linear operator
required0 optimizer updates. Every arm started at F raw risk8.580787232942823e-5;
selection used its training metric, never held targets. No response entries clipped.

| Equal-work continuation | Held native MSE | Held response MSE |
|---|---:|---:|
| Identity | 1.5361881020401613e-5 | .0013158467796221117 |
| Diagonal molecular metric | 1.5528896456001836e-5 | .0008307367869031908 |
| Full molecular metric | 1.4375315135421312e-5 | .0007168617067146061 |

This is a positive finite signal beyond the strong diagonal control, not merely
extra continuation versus the earlier anchor. Full susceptibility improved both
held quantities in this one constructed law. The unchanged true-basal reference
response MSE was1.6868354996074029e-6. There is no evidence here of real tissue,
real perturbations, pretraining benefit, independent patient generalization or
causal accuracy. No seed/cap rescue or second metric run followed the result.

Earlier results explain why this operation was chosen:

- The first molecular-measure check lost native accuracy to a matched direct head;
  response-before-mixture strongly beat pooled-state decoding, while direct plus
  the same known operator was already strong. The positive-measure name alone
  was not the useful increment.
- Weighted joint compression retained reference response information at K=3 and
  improved the earlier basal-exact bridge, while oracle native distortion worsened
  and learned amplitudes remained far from oracle query performance. Within-cell
  mixture shift remained a genuine losing regime.
- Recoverability source cede50b gave same-mixture linear true-basal/H response MSE
  1.6868354996074029e-6/.015440995198805978; nonlinear mixture training gave
  1.9536019012412153e-6/.015432118743338387. There was no material matched-linear
  gain, and true-basal nonlinear error was worse. Scaled pure-state training failed
  badly; that supports mixture-support awareness, not nonlinear superiority.
- The same run executed a no-fit regulatory witness. Intervene-before-mixture
  versus pooled/reanchored MSE was.0006845982888144081, identity change0 and
  zero-regulation commutation difference2.220446049250313e-16. The pooled comparator
  recomputed its equilibrium offset; the gap combines anchoring and nonlinear
  propagation, not a pure same-operator Jensen proof. Parameters were constructed.

All exact earlier metrics, configurations and source IDs remain in construction.json
and their saved result files; their immutable bytes are not duplicated here.
Constructed samples establish only the designed computational law. A new response
decoder, more epochs or a favorable seed is not the next useful question after the
current H-learning signal.

## 7. Actual interfaces and persisted state

The small public operations are:

- `MolecularBank`: fixed query/state/gene profiles, units and source identity.
- `fit_measure`: native-supervised positive H measure; `compress_bank` optionally
  returns assignments, reference weights/masses and distortion history.
- `observable_projection`, `assemble_bridge`, `ObservableBridge`: the earlier
  direct-plus-molecular residual query, with no hidden fitting during assembly.
- `fit_recoverable_operator`, `RecoverableOperator`, `RecoveredModel`: explicit
  reference-mixture fit, analytic raw Jacobian and H-only scenario wrapper.
- `regulatory_response_bank`: supplied-parameter finite production/decay queries.
- `response_pullback_metric`, `fit_metric_native`: frozen molecular sensitivity
  and same-start native learning; raw/metric histories remain distinct.

The current trained native predictor saves only its parameters, image scaler,
feature/base identity, gene order, small bank/config and training gene list. It
needs no metric, RNA or molecular operator to predict native counts. Optional
scenario use saves the operator scaler, signed network, L_p, query/gene order and
source/config alongside the direct predictor. A bridge directory stores its two
small models and correction/projection arrays. No foundation weights or full
reference closure is cloned into each artifact; future large banks should use
immutable content references.

Artifacts are trusted-local prototype NumPy archives with no pickle, not a new
untrusted-archive security or trainer-resume framework. Actual image extraction,
real molecular model loading, capture-unit adapters and full real-data integration
remain external. The stable stagewise_native_risk package supplies an existing
fold-local finite driver and failure receipts when integration is justified;
this round did not rerun its unchanged14-test suite or clone its implementation.

## 8. Earlier own mechanisms: precise difference and reuse

The older `molecular_circuit.py` models a normalized hidden-tree prior with
state-conditioned Poisson rates and exact masked posterior messages;
`molecular_field.py` learns image-conditioned trees with training-only RNA teacher
messages. `compiled_circuit.py` compiles exact depth/degree tensor inference.
Molecular states, image teaching and efficient circuit computation already exist
in this project. The current reference-mixture operator has no tree posterior or
Poisson dependence law; those implementations remain useful if a future H
conditional-distribution model needs them.

`mean_preserving_circuit.py` anchors positive state rates to an independently
fitted H mean with disjoint mean/dependence objectives. Protecting a mean is
inherited. `balanced_program_circuit_20261016.md` adds an expected state-total
margin through information projection; current variable-mass mixtures and
production interventions do not inherit its total cancellation. The earlier
`tissue_state_model_20261014.md` uses a monotone/skew H-spatial root with
count-decoder-tied geometry and forward/adjoint solves. Network response and
nonlinear state inference therefore are not new labels here. Current differences
are the molecular intervention-before-mixture supplier, native-mixture scenario
recovery and response-sensitivity transfer into ordinary finite H training.

This comparison inspected first-level contracts/APIs and equations, not every old
run. It establishes neither a full novelty audit nor scientific superiority.
Fixed dictionaries, quantization, conditional observable regression, task-driven
learning and positive heads are acknowledged foundations. The contribution to
pursue is useful task behavior and computational learning, not component naming.

## 9. Original source trace, reading depth and transfer

The following is selective primary-source reading, with no independent paper
reproduction or full-literature novelty claim. Prior detailed records remain in
Git and the existing peer `math_ai_transfer.md`; no new paper collection is needed.

- **CPA**, Lotfollahi et al.,2023, DOI10.15252/msb.202211517.
  [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10258562/) indexed Methods/Training
  and [official model.py](https://raw.githubusercontent.com/facebookresearch/CPA/main/cpa/model.py)
  lines310-459 were read. Dose-scaled latent condition addition followed by
  nonlinear decoding motivates a response supplier. Original prediction consumes
  molecular expression; it is not an H-only bridge. Direct full paper open was
  challenged; no full supplement reading is claimed.
- **CellCap**, Xu et al., inspected2024 preprint DOI10.1101/2024.03.14.585078.
  [Primary text](https://pmc.ncbi.nlm.nih.gov/articles/PMC10979976/) sections2.1,
  4.1,4.1.1-4.1.2,4.1.6 indexed text read. State-dependent response amplitudes and
  linear-decoder interpretation inform observable design. Missing displayed
  equations and supplement were not fully read; no identifiability result imported.
- **CellOT**, Bunne et al.,2023, DOI10.1038/s41592-023-01969-x.
  Prior full-core reading is indexed in
  `literature/direction_discovery_20261012/adjacent_sources.jsonl`.
  [Official implementation](https://raw.githubusercontent.com/bunnech/cellot/main/cellot/models/cellot.py)
  lines94-139 freshly read. Molecular transport losses are useful foundations;
  they do not identify a cross-modal H-to-RNA coupling. Publisher reopen failed.
- **scGPT**, Cui et al.,2024, DOI10.1038/s41592-024-02201-0.
  [Generation source](https://raw.githubusercontent.com/bowang-lab/scGPT/main/scgpt/model/generation_model.py)
  forward192-224, pred_perturb271-321, decoder344-404 read. Gene values and
  perturbation flags enter that operator; explicit-zero sampling may enter its
  output. Neither native count calibration nor perturbation validity follows
  from an available generation API. No weights were loaded.
- **scFoundation**, Hao et al.,2024, DOI10.1038/s41592-024-02305-7.
  [Official README](https://github.com/biomap-research/scFoundation/blob/main/model/README.md)
  and [embedding code](https://github.com/biomap-research/scFoundation/blob/main/model/get_embedding.py)
  input/output/loading sections read. Gene alignment, normalization and depth
  tokens constrain reuse; inspected expression output is marked not recommended.
  Encoder geometry plus measured profiles is a possible bank route, not an
  established ready resource or automatic count decoder.
- **Conditional embeddings**, Song et al.,ICML2009,
  [original paper](https://icml.cc/2009/papers/538.pdf). Peer read pp1-4,
  sections2-4/Eqs1-9. Conditional expectations of observables motivate the measure;
  signed RKHS coefficients and their function-space assumptions do not supply
  positivity, causality or a tower-property guarantee for the present neural map.
- **Lloyd quantization**,1982, IEEE IT28:129-137,
  [primary scan](https://pzs.dstu.dp.ua/ComputerGraphics/ic/bibl/lloyd-1982.pdf).
  Problem formulation and pp130-131 sectionsIV-V centroid/partition equations
  read, independently by peer as well. Weighted finite observable clustering is
  our task adaptation of those least-squares conditions.
- **Task-driven dictionary learning**, Mairal et al.,2012, TPAMI34:791-804,
  [author paper](https://www.di.ens.fr/~fbach/taskdriven_mairal2012.pdf).
  Sections3.1-3.2,4.1 Proposition1/Eqs16-17 and4.2 Algorithm1 read. Representation
  should serve its downstream task. The paper's elastic-net active-set derivatives
  are not claimed as the algorithm of the current ordinary finite neural fit.
- **CellOracle**, Kamimoto et al.,2023, DOI10.1038/s41586-022-05688-9,
  [primary article](https://www.nature.com/articles/s41586-022-05688-9).
  Indexed GRN inference/signal propagation and Extended Data1 read; peer read
  PMC9946838. [Official source](https://raw.githubusercontent.com/morris-lab/CellOracle/master/celloracle/trajectory/oracle_core.py)
  simulate_shift lines595-788 inspected. Context-specific regulatory coefficients
  and perturbation propagation motivate the molecular supplier. Our positive
  production/decay recurrence is a different proposed parameterization, not a
  reproduction or validation of inferred regulatory biology.
- **RENGE**,2023,
  [primary article](https://www.nature.com/articles/s42003-023-05594-4).
  Main methodological description/Fig1c indexed text read only: time-indexed
  regulation-order propagation separates direct and indirect effects. Its full
  derivation/code were not audited. **EDMD**, Williams et al.,2015: peer primary
  pp1314-1316 section2.2/Eqs10-13 read, K=G^+A; exact trace in math_ai_transfer.md.
  It motivates response-closed observables, not an already verified molecular
  closure or H-conditional dynamical model.

## 10. Next useful step and open algorithm choices

Prepare the smallest legitimate molecular-bank/observation bridge needed to ask
whether this learning geometry helps an actual native expression problem. The
necessary ingredients are a permitted basal reference with compatible gene IDs,
recorded state weights and scale; a separately justified response source or
regulatory model with meaningful condition/time/dose; and a fitting-boundary
adapter from its measurement convention to expected native captured expression.
Normalization cannot be chosen from held RNA or assumed equivalent across assays.
Existing manifests are routing evidence, not proof that such a bank is ready.
No download, model-weight load, server task or real-data run is released here.

The next narrow feasibility question is whether a legitimate source produces a
stable, image-relevant sensitivity geometry after this observation bridge, while
matched identity and diagonal controls remain strong. Prepare concrete source,
unit and cost choices before resource decisions. Broader validation follows a
useful signal; more generic guards or another decoder/seed search do not answer
this molecular-transfer question.

Algorithm choices remain open: state-dependent regulatory susceptibilities may
improve over the current fixed linear geometry; a reliable H conditional basal
model could support response expectations rather than plug-in scenarios; a
basal-recoverable, response-closed basis could enable efficient time composition;
or the simpler diagonal transfer may prove adequate on real data. None is selected
merely because code exists. Preserve earlier positive/negative evidence, compare
actual changed operations, and let the user own final mainline/material scope.
