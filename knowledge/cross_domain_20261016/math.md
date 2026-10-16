# Query functionals, observation equivalence, and spatial second moments

2026-10-16. Mathematical literature packet. Status: original-paper reading plus
explicit derivations and proposed algorithms; no real-data fit or demonstrated
VirtualST improvement. Sole writer: mathematics delegate. Source metadata,
read-depth, and acquisition receipts are in
`literature/cross_domain_20261016/math/`. Originals/full text are ignored under
`work/cross_domain_literature_20261016/math/` only.

## Consequential construction

For a new spatial coactivity capability, change the supervised mathematical
object from a vector of gene means to an image-conditioned second-moment
operator. Learn native-support or prespecified neighborhood query products
directly from paired ST through a declared count-measurement law. A full
unpaired RNA reference and even perfect gene conditional means cannot identify
this operator in general. The counterexample below proves the distinction.

For reference-assisted off-panel queries, keep the admissible H–RNA couplings
instead of treating one entropic alignment as the identified biological map.
Compute a requested functional's extrema or dual witness over that set. This
changes the fitting/inference target from recovering an arbitrary latent state
to recovering the useful functional. It is a reference-dependent sensitivity
construction until source transport and statistical uncertainty are justified.
Neither this formulation nor generic query abstention is, alone, an established
useful methods contribution. A paired-data or supported-query benefit must beat
strong same-information direct predictors and reference-completion models.

RedeHist already predicts a full transcriptome using H-derived nuclei/abundance
and a complete single-cell reference; off-panel output is existing capability.
The old `B beta(H)` route is not a required parameterization here. Global shared
image learning supplies cross-image constraints; per-spot free latent variables
are a different information/model class. The coupling construction can include
both global constraints and local observations explicitly.

## Three original sources and what changes

**MATH-JN-2009 — Juditsky and Nemirovski, Nonparametric estimation by convex
programming.** [Published author-hosted original](https://www2.isye.gatech.edu/~nemirovs/AnnStat_Saddle_2009.pdf),
DOI10.1214/08-AOS654; [arXiv0908.3108v1 lineage](https://arxiv.org/abs/0908.3108v1).
The original object is `g^T x`, with `x` in a tractable convex compact set and
observations distributed as `p_{A(x)}`, where `A` is affine. Under their good
observation-family conditions, Theorems3.1–3.2 construct affine estimates whose
epsilon-risk is within an explicit constant of minimax risk. Proposition3.1,
Eq3.6 makes difficulty depend on functional variation between Hellinger-close
observation laws. Poisson/product examples and PET use independent count
channels with a known linear observation map. Essential locators: PDFpp3–13
(printed2280–2290), particularly pp6,9–12; PETpp15–17 (2292–2294). All main body
pp1–21 was read, including the saddle-point and testing proofs; pp22–23 references
were inspected. Original formulas visually checked on pp6,11,16. Transfer:
estimate query functionals without claiming full-state recovery. Neural,
estimated-reference, dependent-spot fitting does not inherit this theorem.

**MATH-ALLMAN-2009 — Allman, Matias and Rhodes, Identifiability of parameters in
latent structure models with many observed variables.**
[arXiv0809.5032v2, 2009-09-01](https://arxiv.org/abs/0809.5032v2),
DOI10.1214/09-AOS689. Their object is a finite latent-class/product-mixture
parameterization. Theorem1/Corollary2 identify three-view factors up to labels
when the sum of row Kruskal ranks is at least `2r+2`, with positive mixture
weights and a known number of classes. Theorem4 groups many observations into
three conditionally independent blocks; Corollary5 gives the sufficient binary
feature bound `p >= 2 ceil(log2 r)+1`. Theorems8–9 treat nonparametric independent
views/blocks with linear independence. Relevant proof mechanism: grouping,
rank-preserving marginals, and cut-point partitions. Essential PDFpp9–14,18–24,
30–32; these statements and proofs were read deeply. Intro/backgroundpp1–8 and
HMM/graph statementspp14–18 were read; detailed HMM/graph proofspp24–29 were not
fully audited. Original pp11,22,31 visually checked. Transfer: an identifiable
RNA mixture still needs an H–RNA bridge. Three deterministic image augmentations
do not establish the required biological conditional independence.

**MATH-ZHANG-2025 — Zhang and Richardson, Bounds on the Distribution of a Sum
of Two Random Variables: Revisiting a problem of Kolmogorov with application to
Individual Treatment Effects.**
[arXiv2405.08806v2, 2025-03-25](https://arxiv.org/abs/2405.08806v2); PDF title page
says March27,2025, retained as a date discrepancy rather than a second version.
Original contribution: distinguish pointwise best bounds, attainment and a
single coupling attaining bounds uniformly; repair difference-distribution bounds
with atoms. Theorem15 proves attainment for a discrete marginal. Theorem25 uses
`P(Y<y)` in difference bounds, retaining atom masses. Essential PDFpp5–14,20–31;
main statements, Theorem13/15 proofs and Theorem25 derivation read deeply; other
main-text proofs read, appendicespp33–46 not audited. Formulaspp7,12,26 and
Figure4p25 visually checked. Figure4's caption repeats inequality signs
inconsistently with Table1/Theorem22; use the equations/table, not the caption.
Transfer: count thresholds and discrete program contrasts require explicit
`<` versus `<=`; plug-in marginals do not identify a joint event distribution.

**Acquired but not counted as deep reading:** Donoho1994, Statistical estimation
and optimal recovery, DOI10.1214/aos/1176325367, author-hosted33-page scan. Both
`pdftotext` and PyMuPDF extracted zero characters on every page (the full output
has only33 page breaks). No OCR tool was detected in PATH. Berkeley's alternative
gave403 through web; Euclid returned a shell. Preserve these failures. JN2009
provides an extractable original extension; no Donoho theorem is attributed to
a paper we did not successfully read.

## 1. Define observations before an inverse problem

Let `H` be the legal image input including declared spatial support/coordinates.
Let `Y` be observed captured counts and `Lambda` a nonnegative latent captured
intensity field for a specified assay. Biological molecule abundance is a
different object if capture is unknown. A query can be:

1. Linear mean: `E[sum_i,g a_ig Lambda_ig | H]`.
2. Second moment: `E[(a^T Lambda)(b^T Lambda) | H]`.
3. Event: `P(a^T Lambda > t, b^T Lambda > u | H)`.

The first is determined by gene means. The second generally also needs
conditional covariance. The third generally needs more than second moments.
Changing support or pooling preserves these distinctions. A sum of predicted
means is not the probability of coactivity, and a fitted second-moment model
does not automatically identify a threshold-event probability.

For any model class `X`, let `O(x)` denote the entire law of all legal observed
training information, including source groups, available RNA panels and image
inputs. Define `x ~ x'` iff `O(x)=O(x')`. **Own elementary derivation:** a scalar
target `T(x)` is point-identified on this model class exactly when it is constant
on every such equivalence class. If two equivalent objects have target values
`t0,t1`, every estimator has the same distribution under them. Since
`[(z-t0)^2+(z-t1)^2]/2 >= (t1-t0)^2/4`, the worst of the two squared risks is at
least `(t1-t0)^2/4`. This lower bound holds with arbitrarily many observations
of the unchanged information. It does not assert that actual H&E is devoid
of information or preclude a richer paired training statistic.

The local known-linear special case is `O(x)=Ax`, `T(x)=c^T x`. On a relative
interior where feasible differences span `ker A`, point-identification is
equivalent to `c` belonging to `range(A^T)`. On constrained boundary faces use
the actual feasible-difference span instead. A neural network or a positivity
constraint can restrict the class; that restriction must be declared and tested.
It is not extra measured information.

## 2. Full reference does not determine image-conditioned coactivity

**Own exact counterexample.** `P(H=0)=P(H=1)=1/2`; the measured paired anchor
`A` is constant. The complete unpaired RNA joint reference puts probability1/4
on each `Q=(0,0),(0,1),(1,0),(1,1)`.

| World | RNA states given H=0 | RNA states given H=1 |
|---|---|---|
| + | `(0,0),(1,1)`, each1/2 | `(0,1),(1,0)`, each1/2 |
| - | `(0,1),(1,0)`, each1/2 | `(0,0),(1,1)`, each1/2 |

Both worlds have the same full reference RNA distribution, the same paired
`P(H,A)`, and identical individual gene means `E[Q1|H]=E[Q2|H]=1/2` everywhere.
Yet `P(Q1=Q2=1|H=0)` is1/2 in world+ and0 in world-. Global RNA coactivation
is1/4 in both. Thus even oracle image-conditioned means plus the complete RNA
reference fail to identify the conditional event or cross moment. A shared
global learner can represent either world with a simple H-dependent rule.
Its shared architecture alone does not select the biological world. At H=0,
the indistinguishable-world squared-risk lower bound is1/16.

The same construction with two native supports and one binary latent intensity
per support gives equal per-support means and different expected neighbor
products. Single-cell reference measurements contain no spatial adjacency law.
A reference-based spatial coupling is an additional structural assumption.

This counterexample survives more information than the actual anchor contract
provides. It does not show that an informative chosen anchor panel is useless;
an anchor that resolves the relevant coupling can shrink the admissible set.
Nor does it license replacing a global shared learner with unconstrained
per-spot NNLS when comparing methods.

## 3. An explicit query-first coupling algorithm

This is a proposed finite construction, using familiar linear-programming and
transport foundations; novelty and benefit are unproved. Discretize legal image
features into `h=1..L` with masses `p_h`, and RNA reference states into `k=1..K`
with masses `r_k`. Both discretizations and any learned preprocessing are fitted
inside the relevant source boundary. Let `Pi_hk` be their unknown joint mass:

```
Pi >= 0,  sum_k Pi_hk=p_h,  sum_h Pi_hk=r_k.
```

The column equality assumes the reference and target share the specified RNA
population after declared assay/mixture adjustment. If not defensible, relax
it by an explicit discrepancy set. scRNA and captured spot RNA are not freely
interchangeable states. This equality is a source-transport assumption.

Paired data can add local constraints such as
`sum_k Pi_hk a_g(k)=p_h m_g(h)` or stronger binned anchor-distribution constraints.
Global shared constraints can instead/additionally be
`sum_hk Pi_hk f_j(h) a_g(k)=b_jg` for fixed image features `f_j`. These constraints
retain the cross-image information omitted by independent per-spot recovery.
For a spatial query use a state space containing the required multi-support
configuration; a one-support RNA reference cannot silently supply it.

Write all exact constraints `M vec(Pi)=b`. For a fixed query cost `c_hk`, solve

```
L_c = min_{x>=0, Mx=b} c^T x,
U_c = max_{x>=0, Mx=b} c^T x.
```

For example, `c_hk=1[h=h0] q(k)/p_h0` asks a conditional RNA functional in image
bin h0. With nonempty finite marginals this is a compact polytope; extrema
are attained. The scalar minimax center is `(L_c+U_c)/2` for worst absolute
error across the feasible set; it is not automatically the pointwise best
biological predictor. The exact duals are:

```
L_c = max_v b^T v subject to M^T v <= c,
U_c = min_u b^T u subject to M^T u >= c.
```

**Own derivation:** if `c=M^T v`, the query equals `v^T b` for every feasible
coupling. Thus a query can be recoverable although the coupling is not. For
noisy constraints `|Mx-bhat|<=delta`, any `M^T u>=c` gives the upper witness
`u^T bhat + delta^T |u|`; analogous lower witnesses apply. A small dual norm
means less amplification of observation errors. The bounds remain deterministic
sensitivity sets unless simultaneous valid uncertainty bounds on `b` and the
reference are independently established. Finite-reference error, learned image
bins, source shift, and donor dependence cannot be omitted from a coverage claim.

**Training/deployment computation:** fit paired anchor observations or cross
moments from fitting donors only; freeze state maps and discrepancy tolerances;
assemble the shared feasible set; solve query LPs and keep primal/dual residuals;
learn/amortize dual readouts only with a checked residual certificate; query new
H using its frozen bin or prespecified interpolation. New H outside supported
image regions has no automatic extrapolation guarantee. An entropy-regularized
coupling can be returned as a point prediction but cannot narrow the legitimate
set by itself. Large L-by-K storage motivates constraint generation/dual
amortization; it is a computational proposal, not measured cost savings.

The strongest same-information controls are direct paired H-to-query regression,
reference regression/completion composed with an H-to-anchor predictor, and a
standard entropic OT/reference decoder using the identical data and features.
For an identified query, ordinary direct/reference regression may already be
optimal enough. The algorithm earns a role only if its witnesses meaningfully
improve useful query error or supervision requirements, not because it produces
wide intervals. Compare sensitivities under matched tolerance rules.

## 4. Information geometry gives a query-specific stability object

JN2009's theorem directly applies to its specified convex observation models.
The following specialization is an **own derivation of its geometry**, not a
VirtualST minimax theorem. For independent `Y_a~Poisson(mu_a)`, summing the
square root of the two likelihoods yields

```
Aff(P_mu,P_nu)
 = exp[-(1/2) sum_a (sqrt(mu_a)-sqrt(nu_a))^2].
```

For `mu=A x`, `nu=A x'`, define a query modulus over a stated feasible set:

```
omega_c(r) = sup { |c^T(x-x')| : x,x' in X,
                  sum_a (sqrt((Ax)_a)-sqrt((Ax')_a))^2 <= 2r }.
```

It measures query separation between observationally close objects. At zero
distance, nonzero modulus is structural ambiguity. For repeated independent
measurements of the same signal, affinity multiplies and the exponent scales;
thousands of dependent spots from a few patients do not provide those repeats.
Unknown or learned `A`, neural nonconvexity, platform changes and dependent
count channels remove the direct theorem's premises. The construction still
suggests choosing stable functionals rather than reconstructing every latent
coordinate. Existing global BAIT/panel work is handled elsewhere; this note
does not propose another per-spot Fisher acquisition score.

## 5. Directly learn a captured-intensity second-moment field

This develops the root's proposed second-order target. Let `a,b` be fixed
weights over native nonoverlapping capture units times genes; overlapping
regions/programs are represented by overlapping weights on this same base.
Assume conditional on the complete captured-intensity vector `Lambda`, the
base counts are independent Poisson. Then

```
E[(a^T Y)(b^T Y) | Lambda]
 = (a^T Lambda)(b^T Lambda) + sum_l a_l b_l Lambda_l.

T_ab(Y) = (a^T Y)(b^T Y) - sum_l a_l b_l Y_l,
E[T_ab(Y)|H] = E[(a^T Lambda)(b^T Lambda)|H].
```

**Own exact moment identity.** Expand the product and use
`E[Y_l Y_m|Lambda]=Lambda_l Lambda_m+1[l=m]Lambda_l`.
For two different genes at the same support the correction is0. For the same
gene/support it is `Y(Y-1)`. For overlapping program sums the correction is
`sum_g W_pg W_qg Y_ig`. Across disjoint native supports it is0; across overlapping
regions it includes their overlap. Removing only same-gene terms at matching
region IDs is wrong when two different region IDs share native supports.

For a fixed H-only graph/region kernel `W_ij`, a prespecified query is

```
F_pq,W(H) = E[sum_ij W_ij (w_p^T Lambda_i)(w_q^T Lambda_j) | H].
```

Construct its training label by the same weighted sum of corrected products.
Define W using legal coordinates/images before RNA outcomes, or explicitly
model any label-dependent selection. The target is expected spatial coactivity
on measured supports. It is neither contact frequency, a cell interaction,
a TLS diagnosis, nor an exceedance probability.

With finite conditional second moment of the noisy product (a sufficient
condition is finite fourth latent moments), conditional squared loss obeys

```
E[(f(H)-T(Y))^2 | H]
 = (f(H)-F(H))^2 + Var(T(Y)|H).
```

The unrestricted population optimum is exactly F. For two frozen predictors,
the expectation of their paired noisy-label loss difference equals the difference
of their latent-target squared errors; the common label variance cancels.
Finite-sample variance may still be severe. Fixed/patient-weighted losses define
the target patient/query population explicitly. Neural finite-family projection,
source shift and optimization can prevent recovery; unbiased targets do not
prove a useful method increment.

One coherent positive parameterization is a lognormal latent intensity field:

```
Lambda_l = mu_l(H) exp[Z_l-C_ll(H)/2], Z|H~N(0,C(H)), C(H) PSD.
K_lm(H) = E[Lambda_l Lambda_m|H]
        = mu_l(H) mu_m(H) exp[C_lm(H)].
```

Choose `C_lm = <u_l(H),u_m(H)> k(d_lm)` with a positive semidefinite spatial
kernel k. The Gram matrix and spatial kernel matrix have a positive semidefinite
Hadamard product, so C is valid. This is a known lognormal moment construction,
not a new distributional theorem; its task-specific proposal is fitting fixed
spatial query products rather than sampling a full transcriptome. It allows
negative off-diagonal C entries while preserving a valid full field. An arbitrary
distance function k or arbitrary positive pairwise K does not establish joint
validity. PSD plus entrywise positivity is not, in general, sufficient to make
K the second moment of a nonnegative vector. Structural zeros and non-lognormal
dependencies remain limitations. No threshold-event inference follows from K.

Fit fixed query predictions from `K` to the corrected labels. Keep the baseline
mean learner fixed/shared where feasible; otherwise include identical mean fits
for every arm. Charge any unpaired reference regularizer as extra information
and compare identical references in the direct-query model. A low-rank field's
possible benefit is sharing across gene pairs, spatial distances and regions;
this is a conjecture requiring a matched test. Generic diffusion/generation and
known program-space prediction are prior art; novelty cannot be the word
"coactivity" or merely a program head.

Coordination update from the root's independent ST/AI reading: STFlow(ICML2025)
already models a whole-slide joint law, so it is an essential aligned-information
comparator. LLP-MM(arXiv2610.21262v1, reported first2026-10-15) already uses
factorial moment matching under conditional label independence. These are
collaborator-reported primary-source findings, not separately deep-read papers
by this mathematics delegate. The integrated packet must use the root's exact
reading receipts. Factorial correction itself is therefore an established tool;
any contribution must lie in a useful task-specific estimator/capability and
matched evidence, with the independence premises retained.

### Measurement counterexamples that change the interpretation

* **Shared capture:** if `Y_g|lambda,S ~ Poisson(S lambda_g)` independently given
  the biological rates and shared S, the corrected product targets
  `E[S^2 lambda_g lambda_h|H]`. It does not remove capture variation. For
  S=0 or2 equiprobably, E[S]=1 and E[S^2]=2: same first-moment capture scale,
  doubled second moment. This is an exact confounder, not finite-sample noise.
* **Fixed-total multinomial:** conditional gene counts are negatively dependent;
  `E[Y_gY_h-1[g=h]Y_g|N,p]=N(N-1)p_g p_h`. For N>=2, dividing by N(N-1) targets
  profile-proportion products under that model. A Poisson interpretation after
  noisy library normalization is unjustified. Conditioning/filtering on N can
  also change the target population and must be declared.
* **Overdispersion/cross-channel noise:** residual covariance conditional on the
  stated Lambda adds a term beyond the Poisson diagonal. Choose the captured
  observation query directly or write the expanded measurement model; do not
  call the uncorrected result biological covariance.
* **Reference resolution:** cell-level coexpression can constrain within-cell
  moments under a valid aggregation model. It does not identify cross-spot
  neighbor dependence; aggregation of mixtures changes second moments.

## 6. What multi-view theory permits

Allman2009 identifies a generative latent mixture from a *joint distribution*
of at least three genuinely conditionally independent informative views, with
the stated rank conditions. It does not say that three encoders of one image
or three gene panels measured on different people identify their coupling.
RNA-only mixture identification can be useful to define a reference, while
the image bridge remains missing. The case r=2 already needs row Kruskal ranks
summing to6. Equal conditional view distributions lose rank and defeat the
theorem. Near rank deficiency can be numerically unstable despite generic
identifiability; measure-zero exceptional sets are not a finite-sample error
bound. Nuclei counts, texture and a global H embedding are not independent
merely because they use separate neural branches.

A possible future generative model should justify conditional independence
from its actual observation mechanism and measure residual cross-view
dependence. Until then, use direct query learning as the primary comparison
and label multiview latent explanations as model-dependent. No new wet-lab
view is assumed available.

## 7. Smallest public-data discriminator, proposed only

The first test can use existing audited paired H&E/native ST cache; it needs no
new large dataset or model weights. The current eight HER2ST cases are adaptive
source material with patient aliases unresolved; they are not independent
confirmation. Exact supports/count assay/masks and existing source split must
be reused or prospectively changed with an explicit new experiment record.

**One fixed target:** externally define a small set of gene/program pairs and
one or two native neighborhood kernels, then compare the conditional mean of
their captured-count products (or captured-intensity products only under the
stated Poisson law). Preserve zeros and deterministic support overlap. Do not
select the pairs or distance after looking for favorable residual covariance.

**Indispensable equal-information arms:** (i) product of the same fitted H-only
gene means; (ii) direct H/image-pair-to-query regression with comparable
capacity and fitting opportunity; (iii) shared positive second-moment field;
(iv) the same field with its covariance/interaction term fixed to0. If using an
unpaired reference, provide it to every applicable arm, including a strong
reference-completion/decoder baseline. A reference-only query constant tests
whether H adds useful information. Program-space diffusion is a comparator
only if inputs, outputs and supervision align; its existence blocks a generic
first-program-generation claim.

Evaluate patient/source-level paired differences in fixed noisy-query squared
loss, between-source consistency, captured first-moment fidelity, cost and
support robustness. If direct regression explains the improvement, the moment
field has not shown a unique useful increment. If the covariance term cannot
improve over product means, do not widen the query list, tune distance/rank
or relabel a different endpoint as the original success. A useful shared
generalization or paired-label-efficiency effect remains an empirical goal.

The finite coupling example should precede any scientific fit as a cheap
mathematical discriminator: margins plus oracle single-gene means leave
H=0 coactivation in[0,1/2]; adding one exact H-conditioned coactivation constraint
shrinks it to a point. This only demonstrates which statistic changes
identification, not that real H&E predicts it. The ignored
`check_derivations.py`/`derivation_checks.json` contain the finite LP and overlap
arithmetic receipt. No empirical scientific execution is included in this packet.

## Assumption/claim ledger

| Claim | Type | Needed premise | Failure response |
|---|---|---|---|
| JN affine near-minimax epsilon-risk | Direct source theorem | Convex compact X, affine known observation map, good observation family | Do not transfer the guarantee to learned neural/reference models |
| Query constant on observational equivalence classes | Own elementary characterization | Full legal observed law and model class explicitly specified | Enlarge the identified set or add a justified observation |
| LP extrema/dual witnesses | Own finite-dimensional specialization of standard LP | Feasible compact finite coupling set and declared margins | Report infeasibility/reference mismatch; no forced alignment |
| H-conditioned coactivation differs with identical reference/means | Own exact counterexample | Four binary RNA states and two H bins | Retain as negative evidence against mean-product identifiability |
| Corrected products identify latent captured second moments | Own exact derivation | Conditional independent Poisson base counts | Change the measurement target/model; preserve overlap/capture limits |
| Shared lognormal field improves query prediction | Conjectured algorithmic benefit | Useful low-rank dependence sharing and learnable H signal | Compare direct query regression; stop unique-mechanism claim if explained |
| Three views identify a latent mixture | Direct source theorem | Jointly observed conditional-independent views, rank and class-number conditions | Do not infer it from architecture or unmatched cohorts |
| Marginal difference bounds retain count atoms | Direct source theorem/derivation | Correct threshold convention and true compatible marginal laws | Use discrete LP or strict-cdf formula; include source/estimation uncertainty |

Source/search coverage is deliberately bounded to mechanisms, not a systematic
mathematical review. No scientific mainline selection, code implementation,
dataset acquisition, theorem novelty, empirical gain, calibrated coverage,
causal interpretation or clinical diagnosis is claimed.
