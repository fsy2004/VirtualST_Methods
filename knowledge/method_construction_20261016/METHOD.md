# Minimal reference-mean bridge and global query design

2026-10-16. V008 method worker, under the new central hub's isolated ownership
assignment. This is a proposed, unselected method with a minimum computational
implementation and constructed checks. There has been no scientific fit of this
construction. Existing six adaptive invocations and all adverse outcomes retain
their original estimands and meanings. Canonical navigation/Git belong to the hub.

## Useful hypothesis and closest existing operations

At a fixed molecular reference and paired-gene budget, acquire gene columns that
better constrain a shared image predictor's predictions for a fixed disjoint query
panel. The objective is useful paired-label allocation, not a claim that reference
mixing, off-panel output or task-aware gene selection is new. The source audit
`knowledge/offpanel_contract_audit_20261016.md` establishes GeneQuery's stated
held-gene experiment, RedeHist's image-derived abundance times full reference
readout, GenST's fixed supervised panel and PERSIST's reference-only task panels.
`knowledge/query_design_repair_20261016.md` derives the transfer from BAIT to
whole-gene acquisition for a positive count-mean head. Those records give exact
versions, original source URLs, actual reading depth and remaining access gaps.

## Target and information boundary

For a fixed compatible assay/native support, predict the conditional captured-count
mean m(H)=B beta(H). B is a nonnegative G-by-K dictionary learned solely from
unpaired reference RNA, then frozen; each column sums to one. The coefficients
carry mean mass over this catalogue and are not identified cell types. If latent
abundance Z and gene-common capture C obey E[Y|Z,C,H]=CBZ, the legal coefficient is
E[CZ|H], not E[C|H]E[Z|H]. Unknown gene-specific query efficiencies remain an
unidentified transport problem. No target RNA total/size factor is an inference
input, and no cross-assay calibration follows from column normalization.

Paired fitting supplies only images/features and the acquired anchors A. Fixed
queries Q and eligible anchors Gamma are disjoint. Reference RNA may include Q;
paired Q labels and every scalar derived from them are excluded from strict
training, selection, preprocessing and checkpoint selection. The minimum draft
uses 64 Q/64 Gamma within the existing 128-gene catalogue, 32 acquired genes,
K=8 and a 16-dimensional fit-only image projection plus intercept. These are
prospective choices, not evidence of fourfold useful efficiency or laboratory
cost savings. All128 genes have prior project-wide full-panel exposure; held-out
means unavailable only within this candidate interface, not untouched project
information or confirmation. Loss/input APIs accept only N-by-|A| label arrays; they cannot
certify the caller's semantic IDs, data provenance or preprocessing by themselves.

Unrestricted coefficient-mean support requires row(B_Q) subset row(B_A), equivalently
ker(B_A) subset ker(B_Q), with positivity not removing generic interior ambiguity.
Check row-space residual, singular values and B_Q B_A^+ amplification. A separate
parametric-Jacobian support check below does not replace this condition. Exact
anchor means followed by same-B NNLS give exactly the same supported queries as
B beta(H). Finite sample constraints/objectives and panel allocation must earn
their effects against that comparator.

## Shared learner and bounded training

Use supplied legal image features phi_i (including the declared intercept),
W of shape K-by-D, beta_i=softplus(W phi_i), and mu_ig=b_g^T beta_i. The source
`mean_bridge.py` implements the frozen dictionary, positive head, ordered readout,
coefficient/query Jacobians, masks/native zeros, anchor score/gradient and bound
no-pickle persistence. Parameters flatten program first (NumPy C ordering).

L_A(W)=sum_i a_i sum_g-in-A M_ig [mu_ig-Y_ig log(mu_ig)].

a_i are fixed source/section-balanced support weights summing to one. Missing
labels are omitted, without implicit per-candidate renormalization. Native zeros
remain observed. This score targets conditional means without asserting Poisson
sampling truth; a finite head can still be misspecified. The explicit numerical
domain rejects nonpositive/nonfinite means and out-of-bound logits instead of
adding an undisclosed offset or clipping.

The finite solver uses the exact gradient, common reference-only initialization,
fresh final fits and Armijo backtracking with declared finite caps (see the draft
protocol and training source). Provisional acquisition fits are charged separately.
Softplus does not make the objective convex. Reference dictionary fitting, its
validation/stopping and a faithful PERSIST comparator are not implemented or
frozen in this minimum slice; a supplied frozen B is the implementation boundary.

## Actual global acquisition geometry

J_i=d beta_i/d vec(W); x_ig=J_i^T b_g=(D_i b_g) tensor phi_i in program-major order,
where D_i=diag(sigmoid(W phi_i)). For the fixed H-only design pool:

F_g=sum_i a_i M_ig x_ig x_ig^T/mu_ig;
F_A=sum_g-in-A F_g;
T_Q=sum_i v_i sum_q-in-Q w_q x_iq x_iq^T/mu_iq;
Phi(A)=tr(T_Q F_A^+) when range(T_Q) subset range(F_A).

Each candidate is one entire gene column across supports. The former per-image
I_A,i concerns independent beta_i parameters: averaging its inverse is generally
different from inverting the summed information for the same W. The implementation
contains no expression-label argument in geometry/acquisition. T_Q uses predicted
query means/Jacobians and fixed weights, not query counts. Availability metadata
enters acquired-label blocks; model-based query risk is defined on the fixed H pool.

These matrices are working-Poisson/Gauss-Newton curvatures; under a correct mean
they are expected score Hessians. Nonlinear observed Hessians contain residual
second derivatives. Weighted/dependent counts require sandwich and covariance
terms for actual sampling uncertainty. Phi is a local conditioning criterion,
not a variance/coverage certificate or neural generalization theorem.

`global_design.py` uses an exact augmented-pseudoinverse score for each candidate,
checking query support and preserving all candidate nuisance directions. It does
not implement the optional fast Woodbury path. Numerical rank/support tolerances
are explicit, with no ridge used to fabricate observability.
Independent review found and reproduced two numerical defects in the first
source: a moving spectral cutoff could erase an old high-risk direction, and
overflow could turn a nonzero unsupported target into a zero criterion. The
repair scales before spectral arithmetic, validates finite derived quantities,
and rejects any candidate whose numerical retained range loses an old estimable
direction. Such a geometry is a reported numerical failure, not an automatically
removed gene or a successful selection. Exact fixtures remain in the tests and
the original review is preserved with its post-repair status.

The critical fixture is F_A=diag(1,0), T_Q=diag(1,0), F_g=[[1,1],[1,1]]. The true
query trace remains 1 after acquisition (gain 0); projecting F_g into only the
current first-coordinate range falsely gives gain 1/2. Both are checked. SPD
block-Woodbury agrees with the direct calculation on its valid domain. A future
fast path must use one fixed all-candidate/query quotient with an SPD seed, not
change the quotient with each acquired panel.

The selector adds one distinct eligible gene at a time, includes the seed in its
budget and breaks exact score ties by gene ID. Four additions can be made at a
fixed snapshot; then reveal only their labels, refit on the cumulative panel and
rebuild geometry. No cross-round monotonicity or globally optimal panel is claimed.
If F_g and T_Q separate into common image and molecular Kronecker factors, Phi
reduces to the static molecular design times image rank; this exact collapse is
also a constructed check. Image dependence may supply no useful improvement.

## Computation and deployment

For N design supports, G genes and p=KD shared parameters, explicit derivatives
cost O(NGp) memory; gene blocks cost O(NGp^2) arithmetic. This conservative direct
candidate scorer has O(Jp^3) spectral-solve cost per addition for J remaining
genes, plus assembly, and O(p^2) temporary matrix memory. It is not the old
per-spot O(NJK^2) algorithm. With draft K8/D17, p=136; actual real-data cost is
unmeasured. Charge projection, reference/selector work, every provisional/final
fit and serialization. No speed or storage saving is claimed.

Deployment applies the saved fit-only H transform, beta=softplus(W phi), and
requested B rows in requested order. Region means sum native beta before B:
do not sum image features before the nonlinear head. Persistence binds B/W,
gene IDs, anchor IDs, reference ancestry, numerical domain and fitting-boundary
metadata. A complete eventual artifact additionally needs acquisition logs,
the fixed Q/Gamma, transforms, masks/source IDs, solver/cost records and partitions.
The prototype does not discover data paths or launch any experiment.

## Smallest scientific comparison remains a draft

`protocols/method_construction_20261016/minimal_discriminator_DRAFT.md` compares
global/PERSIST query-directed panels crossed with coupled head/anchor-image+NNLS,
plus a reference-only constant and richer 128-paired-label model. Final learner
opportunity is matched within each family; differences in parameter count across
families are reported. No forced seed handicaps PERSIST. Same Q and real missing
masks apply to every arm; a constant or learner-only benefit does not establish
an acquisition gain. The full-label fit is an empirical reference and may lose.

C/D same-assay spot RNA supplies the unpaired reference; A/B supplies H and
anchors; E-H remain the same repeatedly adaptive development evaluation. This
does not create independent patients or confirmation. The metadata pass found
63/62/62/61 available Q headers on E/F/G/H and an unresolved B1 standalone header
check. No Q replacement is allowed. Reference fitting/stopping, PERSIST source
contract and actual support/cost remain unresolved before any real freeze.

An alternative nonlinear spatial moment operation is considered separately in
`capability_comparison.md`, using the literature worker's actual packet. The
reference bridge is not a locked mainline. Constructed-check receipts and exact
source hashes are supplied in this directory's completion record when finished.
