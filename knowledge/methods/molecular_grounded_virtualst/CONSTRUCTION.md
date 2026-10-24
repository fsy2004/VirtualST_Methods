# Molecular response geometry for native VirtualST

Current construction, 2026-10-24. The measured conditional-map pilot was negative;
the measured repair found a stable contrast/endpoint-shared PROGRAM direction;
its H-learning transfer is still untested. It is neither a donor predictor nor
a Jacobian. The broader useful
operation is to learn native expression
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

## 5. Reusable alternatives and their costs

The same module retains positive H mass a(H)=softplus(MLP(H)) and h_p=aB_p,
weighted joint basal/response quantization, and the earlier basal-exact bridge
q_p=dL_p+a(C_p-C_0L_p). These are reusable alternatives, not required branches of
the current learner. Positive factorization is inherited; a is predictive mass,
not identified cell counts. Quantization averages already-decoded responses with
declared reference weights and finite weighted centroid/assignment updates. Its
reference optimum can lose under within-cluster mixture shift. The bridge uses
two paid H networks; fitted basal columns have L_0=I and correction0, while query
corrections can be signed. Its a-head receives a separate native loss, not an
identically zero bridge gradient.

Exact prior derivations and outcomes remain in Git078bc4b705b9514dfb820a25b5d017082f50ef7e
(through compression),cede50b3998187cfc09825084ff8b8a4689a0ff8(recoverability/dynamics),
and9f98fc0ca515cdb47be695ddc4b4d7c43e98eb74(full R0-R11 record), with per-run links
in construction.json. No duplicated source packages or old outcome tables are
needed here. Familiar foundations and a finite failed configuration remain
opportunities for useful improvement rather than automatic vetoes.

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

Selective primary reading; no independent reproduction/full novelty audit is
claimed. Full source-reading detail is preserved at Git9f98fc0 and in the existing
math_ai_transfer.md peer note. Essential current transfers and limits:

- CPA,DOI10.15252/msb.202211517: indexed Methods/Training plus
  [official model.py](https://raw.githubusercontent.com/facebookresearch/CPA/main/cpa/model.py)
  lines310-459. Dose-scaled condition addition and decoding; original query needs
  molecular input. Full direct paper open was challenged.
- CellCap,inspected2024preprint DOI10.1101/2024.03.14.585078:
  [primary text](https://pmc.ncbi.nlm.nih.gov/articles/PMC10979976/) sections2.1,
  4.1.1-4.1.2,4.1.6 indexed text. State-dependent response amplitudes; missing
  displayed equations/supplement not fully read, no identifiability result imported.
- CellOT,DOI10.1038/s41592-023-01969-x: prior full-core index
  literature/direction_discovery_20261012/adjacent_sources.jsonl;
  [official source](https://raw.githubusercontent.com/bunnech/cellot/main/cellot/models/cellot.py)
  lines94-139 freshly read. Molecular transport does not identify H-to-RNA coupling.
- scGPT,DOI10.1038/s41592-024-02201-0:
  [generation source](https://raw.githubusercontent.com/bowang-lab/scGPT/main/scgpt/model/generation_model.py)
  forward192-224,pred_perturb271-321,decoder344-404. Gene values/perturbation flags
  and possible sampling enter; no automatic native calibration or perturbation truth.
- scFoundation,DOI10.1038/s41592-024-02305-7:
  [README](https://github.com/biomap-research/scFoundation/blob/main/model/README.md)
  and get_embedding.py input/output/loading sections. Gene/depth conventions
  constrain reuse; expression output marked not recommended. No weights loaded.
- Song et al.,ICML2009,
  [conditional embeddings](https://icml.cc/2009/papers/538.pdf),peer pp1-4,
  sections2-4/Eqs1-9. Observable expectations motivate the measure; signed RKHS
  coefficients do not supply positivity, causality or a neural tower identity.
- Lloyd,1982,[primary scan](https://pzs.dstu.dp.ua/ComputerGraphics/ic/bibl/lloyd-1982.pdf),
  pp130-131 sectionsIV-V centroid/partition conditions. Weighted observable
  compression is their task adaptation, not a new quantizer theorem.
- Mairal et al.,2012,
  [Task-Driven Dictionary Learning](https://www.di.ens.fr/~fbach/taskdriven_mairal2012.pdf),
  sections3.1-3.2,4.1 Proposition1/Eqs16-17,4.2 Algorithm1. Downstream-task geometry
  motivates learning; its elastic-net active-set solver is not the current trainer.
- CellOracle,DOI10.1038/s41586-022-05688-9:
  [article](https://www.nature.com/articles/s41586-022-05688-9) GRN/signal-propagation
  Methods and ED1; peer PMC9946838;
  [official oracle_core.py](https://raw.githubusercontent.com/morris-lab/CellOracle/master/celloracle/trajectory/oracle_core.py)
  lines595-788. Regulatory propagation motivates the supplier; our production/decay
  recurrence is a different proposed parameterization, not inferred biology.
- RENGE,[primary article](https://www.nature.com/articles/s42003-023-05594-4),main
  description/Fig1c only: time-indexed regulation-order propagation; full derivation
  and code not audited. EDMD,Williams et al.,2015,peer pp1314-1316 section2.2/Eqs10-13,
  K=G^+A: response-closed observable alternative, not established molecular closure.

## 10. Measured-bank intake and native coordinate bridge

The next source is the separate official Kang GSE96583 batch2 count route, not a
partial download of Norman. Resource inspection identifies six files totaling
58,735,516 bytes: control GSM2560248_2.1 and6-hour IFN-beta GSM2560249_2.2 matrices,
their barcodes, stable-gene TSV and combined donor/state annotation. Four complete official metadata files (1,138,666 bytes) are now locally available;
The two complete expression matrices were subsequently acquired by root; total
six-file transfer58,735,516 bytes. The scientific worker has not opened expression
values or fit a measured response model. The annotation uses an R rowname barcode
index and columns tsne1,tsne2,ind,stim,cluster,cell,multiplets. This
identifies a donor-aware PBMC molecular pilot, not a tissue H&E cohort. Rights,
filenames and acquisition evidence remain in resource_intake.json; this adapter
work has read metadata only, with no expression intake or fitting.

`src/virtualst/molecular_bank_io.py` is the separate lean intake adapter; the tested
R11 learner remains unchanged. Installed NumPy/scipy/h5py/anndata were located
read-only. The existing m1_visium_reader.py reads a frozen10x CSC H5 assay with
native barcode joins, not this gene-by-cell MTX/annotation schema. Its explicit
stable-ID join principle is reused. The new local MTX reader uses scipy, stable
ENSEMBL IDs from gene TSV column1, explicit condition/group/state/barcode mapping,
and a condition-plus-barcode join rather than row order. For the actual annotation
set annotation_index_is_barcode=True, group_column=ind, condition column=stim and
state_column=cell. Explicit metadata filters select cell=CD14+ Monocytes and
multiplets=singlet. Root reconciled313 stimulated barcode collisions using the official muscData
preparation ordering plus exact annotation order and condition coverage. The
complete mapping is declared_stim_barcode_map.tsv, identity
GSE96583_BATCH2_STIM_PRODUCER_UNIQUE_NAMES; annotation_identity.json records
its evidence. The reader requires this COMPLETE bijective map explicitly. The adapter never guesses suffix changes, silently
drops those cells or edits raw barcode files. Raw composite IDs are retained.
Gene symbols are not substituted for
stable IDs. A small explicit panel is selected before dense conversion. During the SAME
MTX parse, intake_audit records full sparse shape/stored entries/dtype and checks
all stored values are finite, nonnegative integers; implicit zeros stay zeros.
Only selected genes/cells are scientifically analyzed; whole sparse value
validation is not a whole-transcriptome outcome analysis or a second parse. The
optional tiny-H5AD reader requires X,raw/X or a named layer and never falls back
from an absent count layer. Neither reader acquires data.

`CountTable` declares raw counts, source/matrix identity, row/gene/group/condition/
state IDs. Finite nonnegative integer values are necessary count plausibility,
not proof that a misleading source declaration is truthful. Normalized/log data
and contrasts are rejected as raw counts. Reference means have their own explicit
common-scale units; signed query-minus-control contrasts are separately exposed
as `ReferenceBank.contrasts`, never passed off as positive absolute profiles.

Fit one global reference scale from fitting control groups only:

    c=T_ref / mean_(d in F_ref) mean_(cells in d,control) sum_(g in panel) Y_cg.

The default T_ref=10,000 is a coordinate convention for this declared panel, not
a full-transcriptome molecule total. Apply the SAME c to every cell, donor and
condition, including held-source donors; do not recompute their controls or
normalize stimulated cells to a new total. This preserves measured condition total
shifts while retaining donor capture variation. An earlier group-specific scale
idea was replaced because it would require a new held-group calibration. Count
scale alone cannot distinguish a transcriptional effect from measurement capture.

`build_reference_bank` forms measured means for every explicitly requested
(group,lineage,condition). Each group::lineage is a bank state, its cell counts
are recorded, and each condition must be present. Control and stimulated cells
are paired as group distributions, never fictitious before/after cell pairs.
For a balanced declared group-by-lineage grid, reference weights are equal over
states and therefore equal over groups; no cell-abundance weighting silently gives
a larger donor more influence. Missing combinations are explicit failures rather
than imputed rows. The first pilot uses one lineage.

The native bridge is an optional, separately fitted coordinate transport. On the
common gene panel compute source control means s_g from F_ref and equal-group
observed native F means n_g. Retain only genes observed in every native fitting
group with positive n_g and s_g, recording exclusions. Define positive diagonal
D_g=n_g/s_g. Then native row coordinates are y=x D. This is fitted mean alignment;
it can absorb population composition and assay differences and is not identified
capture correction. Source groups outside the fitted boundary cannot enter it.
No held native expression or response participates in D.

For identical ordered input/output panels,

    L_native=D^-1 L_source D,
    g_native(y)=g_source(y D^-1) D,
    J_native=D^-1 J_source D.

Thus y L_native=(x L_source)D exactly in row-vector convention. The molecular
metric must use J_native in native units, not the untransformed reference J.
For different panels the correct expression would be D_in^-1 L D_out; the first
adapter deliberately supports a single common ordered panel. A changed global
reference scalar c is canceled by the refitted D, an algebraic coordinate
invariance rather than scientific calibration evidence. Unknown/zero genes are
excluded, not assigned arbitrary positive floors. Save the small bridge's ordered
panel,D,fit-group/source identity,control/native means and exclusion reasons;
query transformation needs no RNA.

## 11. First measured pilot, prospective scope and open choices

Before expression outcomes, the primary source question is whether an empirical
control-to-IFN response map transfers across donor distributions within one
predeclared lineage. Choose the metadata-verified label CD14+ Monocytes and multiplets=singlet; retain all source
donors with at least20 cells in each condition for that lineage. If fewer than4
donors qualify, report insufficient donor support; do not silently choose a new
lineage. This criterion is a small pilot feasibility choice, not independent
clinical confirmation. The metadata-only donor ctrl/stim cell counts are:101 202/253;1015 779/671;
1016 369/329;1039 126/165;107 209/169;1244 415/290;1256 390/375;1488 295/348.
All8 satisfy the declared support threshold before RNA outcomes are inspected.
The exact barcode map/source evidence is recorded before expression joins.

Prespecify a small IFN-oriented symbol list for a tractable first panel:
ISG15,IFIT1,IFIT2,IFIT3,IFI6,MX1,MX2,OAS1,OAS2,OAS3,STAT1,IRF7,IFITM1,IFITM3,
RSAD2,USP18. Metadata inspection found all16 listed symbols with unique ENSEMBL IDs.
Map symbols through the source TSV to those stable IDs; report
ambiguous/absent entries. In each donor-held fold retain only genes with positive
fitting control mean; held expression cannot select genes or scale. At least8
eligible genes are required for this declared pilot; otherwise record infeasibility
rather than substituting an outcome-selected panel. This panel is a chosen query
scope, not a claim that those genes are exhaustive or causal regulators.

Use leave-one-donor-out molecular comparison. Fit common control scale and response
operator on the remaining donor profiles only; use the held donor CONTROL profile
as its declared measured molecular input and score its observed stimulated profile
on that fold's fixed panel. This is an RNA-input molecular-bank validation, not
H-only inference. Cell rows estimate donor/state means and do not count as extra
independent donors. Compare training-mean response, a regularized diagonal map and
a matched full linear map. In each fold center inputs/outputs by fitting donor
means, scale control-gene columns by their fitting standard deviations (constant
columns use1), and minimize
||Y_centered-Z B||_F^2/(2 n_F)+(lambda/2)||B||_F^2, lambda=1. Thus
B=(Z^T Z+n_F lambda I)^(-1)Z^T Y_centered; diagonal coefficients use
sum_i Z_ig^2+n_F lambda in their denominators. This is the donor-average
sum-of-gene loss; held scoring separately averages squared errors over genes.
The diagonal control restricts the same coefficient matrix to its diagonal; both
include the fitted output intercept. This fixes the
regularization and coordinate convention before outcomes.
Report every donor, equal-donor MSE and observed cell counts; a median/aggregate
advantage with severe donor losses is not hidden. The first useful criterion is a
held-donor gain over both simple controls without deriving it from cell-level
pseudo-replication. A null/loss points to reference recoverability or support,
not automatic rejection of molecular grounding.

ReferenceBank retains actual condition labels (ctrl/stim), including basal_query=ctrl;
downstream queries must pass that explicit label rather than assuming a default
string basal. No response model is yet selected or fit by this record. The acquired metadata
and resource scope must be registered by root before actual extraction or fitting.
The tiny retained fixture check covers raw/count identity, explicit joins,
control-only scaling, fitting-only native calibration, masks and exact coordinate
conjugation; it establishes arithmetic/intake conduct only. Kang PBMC/IFN does not
supply tissue H&E, native spatial calibration or a true regulatory Jacobian.
A subsequent H test requires a relevant paired tissue dataset and a justified
observation bridge; moment alignment alone is not evidence of that relevance.

Keep algorithm options open: measured state-specific susceptibility may improve
on fixed linear geometry; an H conditional basal distribution could support
response expectations; a response-closed observable basis could enable efficient
time composition; simpler diagonal transfer may suffice. Prepare concrete source,
unit and cost choices before material resource decisions. No download, model
weights, server task, real-data fit, decoder/seed search or broad validation queue
is released by this intake construction. Final mainline and material scope remain
user-owned.

## 12. First measured outcome and constructive reassessment

The predeclared Kang CD14 singlet pilot completed once at source
`ef414a7e7cb378f24822b2da58cb0031122f90c3`, protocol committed at `dc9051a` before
counts/fits. Saved evidence: `work/research_hub_20261016/molecular_native_measure/kang_reference_pilot/run01/`.
Root execution took9.219s, peak364,699,648 bytes,8 donors and5,385 singlets.
The worker read only its saved small result/profiles, not the original matrices.

Equal-donor original mean-UMI MSE was24.278423929506467(training mean),
25.286520478325887(mean delta),878.1645230473017(identity),
26.855441406816958(diagonal ridge),63.46313759602751(full ridge). Full won against
the population mean in only2/8 donors. One fold used15 eligible genes and the
others16, exactly the predeclared fitting-control rule. The input/identity/unit
path succeeded; the full donor-conditional response hypothesis did not. This
measured negative does not inherit or erase the R11 constructed signal, validate
a full biological Jacobian, or justify a lambda/panel/donor/seed rescue.

The responsible information issue is now sharper: stable population induction
may exist while individual donor response amplitude is poorly predictable from
the low-count basal panel. A full basal-to-response coefficient matrix can then
fit donor variation without transferring. One finite result does not reject
molecular grounding, but a new operation must use a more supportable molecular
object rather than assume that conditional matrix is already trustworthy.

## 13. Current repair: measured intervention-program geometry

A transferable response direction is a different scientific object from a
transferable donor-specific basal-to-stimulated map. For already measured
donor/state means on the declared panel, compute fitting-only paired contrasts
delta_d=mu_stim,d-mu_ctrl,d and v=mean_(d in F) delta_d. If v is nonzero, let
u=v/||v|| and define M=I+kappa G uu^T, kappa=1. Its trace per gene matches the
rank-one sensitivity convention. Exactly zero v supplies no identified direction;
record that fact and return identity rather than inventing an axis.

This is a finite measured displacement program, consistent with CellCap's use of
shared activated/repressed programs, not an estimate of a local derivative, a
causal regulatory edge or an individual's response amplitude. It may remain
reproducible even when the attempted conditional regression fails. Conversely,
strong IFN induction can make v almost the stimulated population endpoint. The
endpoint direction is therefore a mandatory same-information comparator; a tie
would support a simpler stable endpoint-program interpretation, not a special
contrast advantage. Prior molecular program ideas remain eligible foundations.

For native learning, first express the program in the intended native count
coordinates. Under y=xD, a PRIMAL displacement transforms as v_native=v_source D;
normalize it in native Euclidean coordinates before forming M. This is NOT the
exact pullback of a fixed source scalar observable u_source: that dual coefficient
would transform as D^-1 u_source. The current operation deliberately transports a
primal response direction and builds a new native metric; it does not claim both
equivalences. D must be fitted on the declared F boundary for the exact source
coordinate convention. The present measured diagnostic uses original mean-UMI
coordinates and identity D; no H-native calibration or real H benefit is inferred.

The H learning operation is complete: freeze this reference-derived M and train
the ordinary positive native head with the existing observed submatrix quadratic
e_O^T M_OO e_O/(2 Dgroups N_group), full covector M_OO e_O/(Dgroups N_group), and
one ridge penalty. It uses the same learner/finite checkpoint protocol described
in section4, with a new provenance for its geometry. Population conditional-mean
targeting for fixed SPD M is unchanged; finite capacity/native-query tradeoffs
remain empirical. Prediction-only native state does not need response RNA or
program estimation at query. The measured program has not yet been tested as an
H teaching metric, and R11's toy gain is not attributed to it.

`fit_contrast_program` in molecular_bank_io.py accepts unique donor-profile rows,
ordered genes and explicit fitting donor IDs. It computes the equal-donor contrast
mean only from F. `ContrastProgram` stores v, source/units/panel/boundary identity,
exposes its unit direction, rank-one metric, explicit primal coordinate transport
and small JSON persistence. Its `project` method uses a supplied held amplitude
ONLY as a subspace diagnostic; it is not a forecast of an unmeasured response.
No tested R11 source, prior pilot result or original MTX file is modified.

The one saved-profile-only geometry check completed at source
`22765483cb05bd77415696312bb8548a07386ba6` in0.9499251s; evidence is
`work/research_hub_20261016/molecular_native_measure/kang_program_geometry/run01/`.
All8 donors and original fold masks were retained. Equal-donor held contrast
energy captured was .9984967627643208 for mean contrast, .9984833930170506 for
stimulated endpoint mean, .8638998608827402 for basal PC1, .7131693569365454 for
basal mean and .1665767644594988 for equal genes. Contrast and endpoint essentially
tied: the useful supported object is a shared population response/endpoint axis,
not a special contrast-specific advantage.

Oracle residual MSE was1.0971921529351218 for contrast and1.1473469885265395 for
endpoint. Those projections use the held response to obtain its amplitude. They
MUST NOT be compared as forecast improvements against the previous mean-delta
forecast MSE25.286520478325887. Stable direction and poor individual amplitude
forecasting coexist; the original full-ridge negative remains unchanged. These
are adaptive same-source molecular subspace observations, not causal or H-only
efficacy evidence.

## 14. Locked thin paired-H development comparison

The actual route is now confirmed in h_image_intake.json: retained image-only
Kaiko ViT-B/16 features for A1,B1,C1,D1,E1,F1,G2,H1,768 dimensions and3,487 native
rows. The original encoder source/receipt says RNA_read=false. No backbone pass,
image rendering, supervised historical wrapper or bank restoration is needed.
Patient/global aliases and pretraining overlap remain unresolved; every case is
historically adaptive development, not new confirmation.

New `src/virtualst/cached_native_io.py` reads only raw image cache and selection
metadata in its feature function. It reconciles exact ordered x-by-y spot IDs and
pixel/grid geometry. A separate label function left-joins selected TSV count
columns by spot ID; count row order differs in all cases. Missing F rows are
A1:17x14,18x20; C1:18x20; D1:11x17,17x14,18x20. Retain them as NaN/false, not
observed zero. Counts outside cache support or duplicate IDs fail. All1,129 F
image rows can contribute to the image-only scaler, while1,123 have count rows.
All2,358 H supports have count rows according to the metadata audit.

Freeze F=A1/B1/C1/D1 and H=E1/F1/G2/H1 with the intake's reported group IDs. Use
the15 common IFN genes, excluding USP18 solely by header availability; stable
ENSEMBL order is explicitly mapped to unique count symbols. No outcome-selected
gene, donor or source changes. Fit descriptor means/scales inside F only.
The H reader requires a completed prediction-seal file and verifies all listed
prediction-file hashes before opening count labels. The driver fixes all cases
and arms and seals every predicted array before any H count read.

The source is the previously measured eight-donor Kang profiles, not a reread or
refit of the original MTX. Forward-only scale D_g is equal-Fgroup observed native
mean divided by source control mean when the denominator is positive. Native
mean0 gives D_g=0. A zero source control mean marks that geometry dimension
unsupported and sets D_g=0. All15 native genes stay in prediction/scoring; there
is no arbitrary floor or panel drop. This forward supported-dimension map is not
an invertible coordinate conjugation. Record every unsupported dimension.

Multiply measured contrast and stimulated endpoint vectors by D, then normalize
in native count coordinates. Compute basal PC1 from centered source control
profiles AFTER D. If an entire transported axis vanishes, use identity geometry
and flag its secondary projection undefined; do not use an arbitrary SVD axis.
For active axes M=I+15uu^T (kappa1); the diagonal arm retains diagonal(M_contrast).
Five matched continuation arms are identity, diagonal contrast, full contrast,
stimulated endpoint and basal PC1. Endpoint is essential because it nearly tied
contrast in the measured molecular check.

Use the unchanged R11 NumPy learner: one shared positive native anchor with
hidden8,seed17,learning_rate.03,ridge1e-6,250 complete Adam steps, then five copies
continued250 steps each from exactly that anchor/scaler with reset moments.
Total1,500 Adam updates; no hyperparameter, seed or cap search. Each arm selects
minimum scheduled own F metric risk, with the initial state included. Also
report the zero-fit equal-Fgroup gene-mean predictor, so an apparent neural gain
is not celebrated when all heads lose to a constant. It changes no neural budget.

Save each small model/history, then all28 logical H predictions (four cases times
anchor, five continuation arms and F-mean). Write prediction_seal.json with every
case/arm and prediction hash before H labels. Only then score original raw counts.
Primary: equal-reported-Hgroup mean squared error over observed native entries,
with every group and all baselines retained. Secondary: contrast-axis projected
native prediction error on complete panel rows, NOT measured IFN response truth.
A null axis gives an undefined secondary score, not a favorable zero.

The entire run is bounded to180 seconds/2GB owned RSS, CPU threads1, zero encoder
forwards. All intake, shared anchor, five continuations, prediction/export and
scoring count. On a budget/error stop retain completed small states/progress and
partial status; do not restart or extend the cap. Input byte pins have already
been checked in the intake record; no unrelated large weight/cache hashing occurs.

This is a legitimate but cross-context molecular-geometry transfer test from
PBMC/IFN to breast native expression. A gain could support that finite predictive
operation; it would not establish patient-specific tissue perturbation accuracy
or repair the negative donor-conditional RNA map. Contrast-versus-endpoint
equivalence remains an informative outcome. The R11 toy gain is not assigned to
this measured program before this comparison runs. Final mainline/material scope
remains user-owned; old cards/results remain frozen.
