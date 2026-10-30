# D405 V039 standalone all-panel conditional-allocation source

Status **UNSELECTED SOURCE PROTOTYPE / OPEN SCIENTIFIC CONSTRUCTION**. Implements
the FINAL all-panel conditional source-free auxiliary learner in
`d405_programme_learning_v039.md`. It replaces the previous variational model
as a separate alternative; it is not stacked with the Gamma programme learner.
All four programme source/record files remain untouched. No scientific fit,
real-data/label access, extraction, install, download, server or Git operation
was performed. AST parsing of the initial two-file revision was executed by
this owner. Root reports the paired-initializer revision preserved with 32
constructed checks at commit `8cc6dc1c71a4f8798a3a9b88fb1b0aa1d9ed45dc`.
That is historical evidence for its pinned bytes. The current nested-response
extension is left to independent checking without owner imports/tests/fits.
Source existence is not scientific
mainline selection or either requested scientific result.

## Actual whole operation and inputs

The existing canonical HField, TrainingField, FeatureScaler, WholeHEncoder and
PartitionContract are reused. Full-field H geometry, all native supports, local
attention and all-key whole-field context remain present, including when query
target IDs select a subset. E0 crops are not cells. The learned encoder returns
a simplex f, explicitly restricting the activity/total maps to affine heads on
that representation. There is one bounded logistic activity a(H) and a separate
positive bounded total map d(H). Both are learned using fitting information.

The caller prospectively supplies two DISTINCT ordered auxiliary gene IDs A
inside the original panel; B contains every other original panel gene in its
original order. Neither gene choice nor biological block validity is inferred
automatically. Emissions p0<p1 are unknown, learned, strictly interior and
separated by a declared minimum gap. Bounded raw parameters map to

    p0 = eps+(1-2*eps-gap)*sigmoid(raw0)
    p1 = p0+gap+(1-eps-p0-gap)*sigmoid(raw1).

Native predictions are

    m_A1 = d*((1-a)*p0+a*p1), m_A2 = d-m_A1,
    m_Bg = (1-a)*c_g0+a*c_g1,

with positive bounded c coefficients. Both A genes and ALL B genes are emitted
in the original panel order. The A panel sum equals d as a model identity;
query never supplies an observed total, library size, source posterior or RNA.
p0,p1 remain in prediction state because they are actual A prediction parameters.

The inherited PartitionContract requires some fitting observations for EACH
reported panel gene and a nonempty native denominator in each source. This
implementation refuses an entirely unmeasured panel gene through that contract.
It does not extend the document's unsupported-gene fallback case; its report
marks this eligibility restriction explicitly. Partial auxiliary rows remain
lawful native-MSE rows. Sources may have zero complete auxiliary rows.

## Source-free conditional teacher and finite fitting

For each complete A row the conditional teacher is the exact two-state mixture
of Binomial(N,p0) and Binomial(N,p1) with weights 1-a and a. It requires the FULL
fixed A pair observed. Missing auxiliary counts are never replaced by zeros.
N=0 remains eligible and supplies conditional probability one. Native risk uses
all observed A+B counts, including zeros and partial-A rows, with each source's
observed-entry MSE averaged equally across sources. Conditional NLL is averaged
over complete A rows within each source, then over the original source set.
Sources without complete rows contribute exactly zero teacher loss by a fixed
convention. No observed-total weighting or source nuisance estimation is used.

The exact nuisance cancellation assumes conditionally independent programme
states across supports and JOINT independence of the shared scalar nuisance
vector and programme vector conditional on H/source. Auxiliary total must be
programme-independent, and all A genes must share the same scalar nuisance.
Gene-independent local Gamma factors violate this simple cancellation. Selection
of complete blocks must preserve the assumed conditional allocation law. These
conditions and source transport are unverified modeling assumptions. Arbitrary
auxiliary L_s(H) does not justify arbitrary target source/H scaling under the
constant target coefficients c. The target mean bridge remains a separate law.

Initialization uses fitting-only source-equal H preprocessing and a saved seed.
The shared encoder has standard finite seeded weights; activity weights are
small random values; ordered emission seeds have fixed interior separation plus
small seeded perturbations. d's intercept is initialized from fitting complete-A
totals, with a declared positive fallback when none exist. B coefficients use
masked fitting means mapped through the projected free-head intercept, with
c0=c1 and zero free-head weights to match constant B functions in both modes. Bounds are
applied before objective evaluation. No programme labels, known rates/emissions,
held counts or witness assignments are accepted as initializer inputs.

Every finite step refreshes the exact two-state posterior on eligible rows and
holds it fixed during backtracking. The negative conditional EM surrogate
contains q*log(q), making it tight at the incumbent. Every trial includes the
SAME full native MSE and declared sum-of-squares parameter penalty; p, activity,
d and B coefficients update jointly. A plain likelihood-only binomial MLE for p
is not used. Both the actual full objective and the full surrogate must be
finite and nonincreasing to accept a changed projected-gradient step. Rejected
or exhausted trials restore the incumbent and produce explicit records.
Nonfinite initialization raises. No global optimum or finite-sample recovery
is claimed. There is no unbounded search, rate clipping or gradient clipping.

## Actual controls, state and finite cost

`AllocationFitSpec(alpha=0)` removes conditional teaching while retaining the
same native map. `AllocationConfig(free_B=True)` keeps the same activity/total/A
head and conditional teacher architecture but replaces B's affine-activity head
with an independent positive bounded head on the shared H simplex. This is a
distinct NONNESTED rival: a sigmoid-affine f head need not contain the complete
tied sigmoid-activity/affine-coefficient family. It is not an exact containment
or operation-removal control. Freeing every A+B native head is not implemented.
The optional free-head constructor uses a forked/restored RNG so that identical
seeds produce identical shared H/activity/total/emission tensors across modes.
Both B heads start at the same constant fitting-derived prediction (up to
floating-point arithmetic). The free head's raw parameter box can prevent an
extreme native fitting mean from being represented at initialization; BOTH
modes use its attainable projected-intercept mean to preserve pairing. In the
restricted head c0=c1 initially; unknown auxiliary emissions/activity retain
nonzero seeded signal, and subsequent coefficient gradients may split c0/c1.
This changes initialization, not the model/objective. No control ranking is known.

### Substantive nested-response extension (current source)

`AllocationConfig(nested_B=True)` is exclusive with `free_B`. It retains ALL
tied H/a/d/p/c parameters, teacher and full-panel prediction semantics, and adds
one affine residual per B gene on concat(f,a). Its coefficients and intercepts
start at exactly zero; optional construction forks/restores the RNG. There are
no random hidden residual features or weights. Shared seeded parameter bytes,
initial predictions and initial complete objective including ridge are therefore
paired with the tied candidate. The global ridge charges every residual
coefficient, adding exactly zero at initialization.

For base mu0=(1-a)c0+a*c1, range U-L and x=(mu0-L)/(U-L), the actual operation is

    den = x+(1-x)*exp(-r)
    mu = mu0+(U-L)*x*(1-x)*[-expm1(-r)]/den.

This equals the declared rational odds tilt x/den without evaluating logit(x).
The correction is EXACTLY zero at residual0 and both endpoints; it retains a
nonzero interior residual gradient (U-L)*x*(1-x) at zero. There is no zero-value
branch that discards this gradient, no clipping and no partition identity
change. Every tied function is represented by zero residual. Endpoints cannot
be escaped: the nested class is not universally flexible or an unrestricted
generic predictor.

Let R be the simplex representation dimension and h the number of B genes.
The new head adds h*(R+2) trainable coefficients/intercepts, and O(n*h*(R+1))
arithmetic per objective pass beyond the same H encoder/teacher. Extra finite
backtracking, gradients and tensors remain charged. Its separate coefficient
bound is positive, default2 and capped20; because sum f=1 and a<=1-eps,
abs(r)<=bound*(3-eps). The rational denominator is at least
exp(-bound*(3-eps))>0 over x in [0,1]. No hidden rate clipping is used.
The fit report records actual extra parameter count and residual bound.

All existing initialize/fit/state/reload/new-H APIs support the new mode;
projection and strict reload validate the residual-specific coefficient bound.
Residual tensors are prediction state because they change native B means.
Counts, masks and responsibilities remain excluded. The SAME full objective
and tight conditional-EM surrogate accept or reject joint model/residual
updates. This permits fitting-only choices including zero teaching/residual,
but does not claim a better finite optimizer or real MSE benefit. A separately
charged fitted-candidate warm start is not implemented; this finite learner
starts paired with the candidate's initial state. Scientific source selection
and any real study remain held under root ownership.

`fit_allocation` returns strict prediction state plus a separate fit report.
State contains original panel/A partition, encoder, activity/total heads,
emission parameters, B head, preprocessing, config and fitting/selection
ancestry. It excludes fitting counts, masks, responsibilities and optimizer.
Exact tensor key closure, dtype, shape, finiteness, CPU location and bounds are
checked at reload. The prediction API accepts only HField and optional target
IDs. It is prediction persistence, not training resume. External JSON pins
source bytes; the artifact itself records implementation filenames and ancestry.
Caller serialization/publication is outside this no-IO learner API.

Per pass count/head work is O(nG) beyond the unchanged full H encoder, plus O(n)
exact binary posterior work. Finite EM/backtracking multiplies this cost.
Native count/prediction tensors and H autograd context are retained; no actual
memory/runtime qualification is claimed. Independent root/checker owns actual
integrated mathematics, finite-fit and fresh-process reload evidence.

## Consequential open learning issues

Unknown-emission finite-mixture identifiability in an admissible population does
not guarantee stable estimation at unique high-dimensional H, small N or few
sources. N=0 and small totals may provide little activity information; latent
ordering only removes label permutation. The affine B restriction can lose to
the free-head control, source/H shifts can invalidate its native bridge, and
complete-block selection may distort the conditional law. A correct auxiliary
teacher can still fail to improve native MSE. Conditional Poisson-multinomial
cancellation is a known foundation already present in project history; a
renamed total/allocation head is not independent originality. No real block has
been shown to satisfy the assumptions and no >=20% result, mainline selection,
resource admission or biological identification follows from this source.
