# Native positive-quadratic learning: original theory and usable distinctions

2026-10-18 / D239. Four focal original-study lineages, selected equations/proofs
and actual page QA; not an exhaustive novelty survey or an executed estimator.
The hub owns the changed learner, source release and real validation. All old
fusion/source/outcome packets remain frozen. Companion notes contain complete
algebra, assumptions, read depth and source byte pins.

## Closest foundations

| Original source | Actual mechanism and selected depth | Transfer and limit |
|---|---|---|
| Marteau-Ferey, Bach, Rudi, NeurIPS2020, [Non-parametric Models for Non-negative Functions](https://proceedings.neurips.cc/paper/2020/hash/968b15768f3d19770471e9436d97913c-Abstract.html) | Main Eq4-7, point representer, Prop4 integration; supplemental compression/dual/integration proofs, critical pixels checked. | Positive PSD quadratic functions, trace/Frobenius penalties and integration via feature second moments are known foundations. Native grouped observations require their own atom-span argument; a point-label rank bound does not carry over unchanged. |
| Journée et al., SIAM J. Optimization2010, [Low-Rank Optimization on the Cone of Positive Semidefinite Matrices](https://doi.org/10.1137/080731359) | Journal pp2327-2335, especially Sec3/KKT/Thm7/Cor8/rank expansion; actual journal pages inspected. | Factorization represents the cone but makes fitting nonconvex. Rank-deficient local minima/SOSP conditions, not arbitrary critical points, yield a PSD certificate. The2008 differently titled preprint is one lineage, not the journal PDF. |
| Beck–Teboulle2009, [FISTA](https://www.tau.ac.il/~becka/FISTA.pdf) | Sec2 model/prox/majorizer, Remark2.1 closed constraints, Sec4 algorithms/Thm4.4; actual printed pp189/190/193/195 inspected. | Spectral prox gives a natural convex-head algorithm. The source objective-value rate needs its step/convexity conditions; finite caps, neural training and prediction quality are separate. |
| Aravkin–Drusvyatskiy–van Leeuwen, [Variable projection without smoothness, version1](https://arxiv.org/abs/1601.05011v1) | Eq9, smoothing examples, Theorem1 and limitations, printed pp1/4-7 inspected. | Exact same-value profiling can avoid differentiating the argmin. The source theorem is real-valued; the fixed-PSD-cone extension is explicitly derived in our note. Landing says2016, served PDF prints2022; no original-2016 byte claim. |

This credits the main representation/optimization foundations. Familiarity does
not veto a useful improvement; the inspected differences do not establish a
novelty priority or an efficacy result either.

## What the native learner actually changes

For fixed atom features z_jg, nonnegative support weights W_ij and PSD gene heads,

`m_jg=z_jg^T Q_g z_jg`,
`S_ig=sum_j W_ij z_jg z_jg^T`,
`mu_ig=tr(Q_g S_ig)`.

With common phi, S_i is shared across genes. Fixed gene transforms may reuse it
with their induced constraints/penalties. Genuinely gene-specific learned features
need S_ig or an equivalent structured computation and honest cost accounting.
These moments are sufficient for this head's algebra, not for all morphology or
biological expression. They must be rebuilt after relevant features/reference
coordinates change. The second moment retains within-support variation that
squaring a pooled mean loses; it supplies no measured subspot/cell truth.

For fixed features/masks/patient weights, choose a single explicit convention:

`F(Q)=.5 sum_observed a_ig*(tr(Q_g S_ig)-Y_ig)^2`
`     +lambda_T sum_g tr(Q_g)+lambda_F/2 sum_g ||Q_g||_F^2`, `Q_g PSD`.

This head is convex; lambda_F>0 makes it strongly convex with a unique minimizer.
Patient weighting, gene/mask reduction and penalty scaling define the estimator.
They cannot be changed silently across folds or controls. The positive-function
source prints different factor-of-two Frobenius conventions in main and dual/
supplement displays; our equations use lambda_F/2 explicitly, not its coefficient
names. Companion profile/factor notes state their own loss reductions; map those
reductions before transferring a gradient or tolerance.

PSD includes Q=0 and zero predictions. Strict positivity requires an explicit
fixed offset or a declared stronger constraint; it is not supplied by the word
"positive". Nonlinear clipping/floors do not automatically preserve the displayed
quadratic objective. Signed off-diagonal terms are allowed by PSD: for example
`[[1,-1],[-1,1]]` gives `(z1-z2)^2`. Entrywise nonnegative or diagonal restrictions
remove useful parts of the class. Trace and Frobenius penalties are distinct.

## Four distinctions that keep the claim testable

**Representation versus optimization.** Q=VV^T with width at least feature dimension
spans the same closed PSD cone when singular factors are allowed. Narrow width
adds a rank restriction; an invertible-only factor excludes the boundary. For a
matched full-width factor comparator, evaluate the identical F(VV^T): trace maps
to factor squared norm, whereas Q Frobenius-squared becomes a quartic factor
penalty. Ordinary factor weight decay is not both penalties. No control arm is
released by this recommendation.

**Factor gradient versus head certificate.** Exact convex KKT is Q PSD, head
gradient G PSD and GQ=0. Factor stationarity only checks GV=0 and can hold at
V=0 with negative curvature. The original factor paper's second-order/local-minimum
qualifications cannot be replaced by "all stationary points are global". Finite
eigenvalue/complementarity tolerances require error/gap bounds, not just a printed
solver-success label.

**Conditional head versus learned features.** A certified head is global only for
its frozen design and stated penalized objective. Feature/backbone, reference
projection or learned support updates make the outer problem nonconvex. The exact
profile-value gradient at a unique head can hold on PSD boundaries even if Q*
is not differentiable. This applies to the same minimized objective, not arbitrary
held risk or an unpenalized component. A finite head produces an approximate
gradient; its error needs an inner certificate and local mixed-derivative control.
The real-valued source theorem is not cited literally over a PSD indicator: the
companion note supplies a separate fixed-cone comparison argument.

**Measured supports versus point representer.** Compression onto the span of all
fitting atom features preserves the native moments/predictions and does not increase
the two matrix penalties. That span is not the span of support means, nor generally
bounded by the native row count. A single rank-two support moment can have a unique
rank-two regularized solution. Therefore an artificial n-native-row factor width
bound could change the class while being called an exact representer.

## Usable spectral fitting and finite evidence

For the canonical penalty and symmetric V=U diag(d) U^T,

`prox_t(V)=U diag(max(d-t*lambda_T,0)/(1+t*lambda_F)) U^T`.

This gives an exact convex-cone proximal step in mathematical arithmetic. Full
Frobenius inner products include both off-diagonal copies; upper-triangle storage
needs the corresponding factor2 or an isometric sqrt(2) convention. FISTA's
original extrapolated points may be indefinite, while its proximal iterates are
PSD; raw quadratic f is defined there. A likelihood/clip evaluated on such points
would be a different algorithm. Original FISTA is not a monotonicity guarantee.

`spectral_prox.md` gives two explicit finite routes: a fresh proximal subgradient
bound with lambda_F>0 and a quadratic Fenchel primal-dual bound, plus the conditions
needed at zero Frobenius strength. The factor note gives a different approximate
KKT bound requiring a known trace radius. These are task deductions, not numerical
certificates already obtained. Count the actual eigensolves/fresh gradients and
verify feasibility/arithmetic errors. The classic asymptotic rate does not alone
certify an arbitrary time-capped head.

## Reference and later joint-law boundaries

Strict patient/alias-excluded residual reference coordinates need both member
IDs and fit ancestry of their values, scale, teacher/normalizer and subtraction
baseline. Masking a query row after fitting such objects on that patient's RNA
is weaker. Shared predictive parameters may legitimately use inner fitting
labels; that does not prove independent reference-residual fitting. Held/scoring
RNA cannot enter S, transforms, panel, stopping or any H-only prediction path.
Reference-off must remove reference-derived coordinates/statistics completely.

An optional joint law after mean freeze must freeze the entire m path, including
features/projections/bank/transforms/gates and Q. Updating a shared feature encoder
while freezing Q alone changes m. Any subsequent normalized stochastic law needs
its own observation/zero/uncertainty evidence; it does not supply native mean
improvement or a new count of independent observations by itself.

The method-level opportunity is an exact native-support representation with a
tractable, diagnosable convex mean head and controlled outer learning, compared
under matched information/function/penalties. Better finite optimization, useful
held raw-MSE gain, data efficiency, total cost and source transfer remain empirical
questions. The old fusion failure and time limits stay intact. This packet adds
no cap/rank/seed rescue, threshold, scientific fit, final-mainline decision or
extra approval/review gate. All source papers/text/renders remain ignored work;
only new v013 notes/metadata are versioned.
