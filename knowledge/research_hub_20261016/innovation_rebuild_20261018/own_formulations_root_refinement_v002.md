# Internal refinement: connect teacher fitting to the deployed mean risk

2026-10-18 / ROOT / D255. This refines the complete candidates in
own_formulations_v001.md after original-source learning and root review. It
contains deductions and executable design, with no source implementation,
scientific import, constructed fit or real validation. Neither route is a final
scientific mainline. The original construction and all earlier failed runs remain.

## 1. What changes in this refinement

The first complete count-teaching construction explicitly exposed finite teacher
error, but left that error as an abstract e. Its actual symmetric half-count
training loss provides a more useful connection. The derivation below links the
teacher's population excess risk to the student's possible count-mean bias.
It gives a reason to train this particular count teacher, not a promise that an
estimated teacher is accurate or that a low empirical loss is sufficient.

The two-projection identity is established in Foulis/Jencova/Pulmannova,
arXiv1501.06374 Theorem4.3. Noise2Self sections3.1/4 already provides bidirectional
molecular prediction and optimal block-conditional means. Our complete teaching
route is a task transfer into H-only image representation learning; no priority
is asserted for bidirectional splitting, the SUM or the projection algebra.
R=P+Q-I is a self-adjoint contraction, generally not a projection/Rao-Blackwell
estimator. Positive complementary predictions make this particular target
nonnegative; R is not a positive operator on arbitrary functions.

## 2. An explicit finite-teacher excess-risk bridge

Work in the declared actually observed count population with finite second
moments, full lawful H/geometry conditioning and A+B=Y. Condition on a fitted
teacher state when necessary. Let

    b*(H,A)=E[B|H,A],       a*(H,B)=E[A|H,B],
    u_B=t_B(H,A)-b*(H,A),  u_A=t_A(H,B)-a*(H,B),
    T*=b*+a*,              T_hat=T*+e,   e=u_B+u_A.

Define the symmetric conditional teacher risk

    L_T(H)=.5 E[||t_B-B||^2+||t_A-A||^2 | H]

Let L_T*(H) denote the same risk with b*,a* substituted. L_T is the unscaled
predictive component of the teacher score, in the
displayed vector norm. The numerical scale and regularizer used by its optimizer
are not part of Delta_T and cannot be substituted for this excess prediction risk.
Conditional squared-loss orthogonality gives

    Delta_T(H)=L_T(H)-L_T*(H)
              =.5 E[||u_B||^2+||u_A||^2 | H] >=0.          (R1)

The two teacher errors can be correlated; no independence is assumed. Hence

    E[||e||^2|H] <= 2 E[||u_B||^2+||u_A||^2|H]
                  =4 Delta_T(H),
    ||E[e|H]||^2 <=4 Delta_T(H).                          (R2)

For a fixed scalar mixing weight alpha in[0,1], the mixed target
U=(1-alpha)Y+alpha T_hat has conditional mean m_alpha=m+alpha E[e|H], where
m=E[Y|H]. Therefore

    ||m_alpha-m||^2 <=4 alpha^2 Delta_T(H).                (R3)

This supplies an explicit teacher-objective-to-mean-bias connection. It is a
population approximation statement relative to the true full-H conditional
teacher. It does not say that a finite neural teacher attains Delta_T=0.
Training-set loss is not Delta_T: the irreducible L_T* is unknown, and a fitted
teacher can generalize poorly to an excluded patient. Compression of H, source
shift and insufficient teacher capacity all belong in Delta_T rather than being
hidden by writing a conditional-expectation symbol.

For any H-only predictor f with finite risk, proper squared loss gives

    R_Y(f)-R_Y(m)=E||f-m||^2
       <=2 E||f-m_alpha||^2+8 alpha^2 E Delta_T(H).        (R4)

The first term includes student approximation, optimization and generalization
to the relevant population; a low fitted mixed-target loss does not establish
it. This is not a bound saying teaching beats an equally trained direct model.
It identifies the two bottlenecks that the construction must address: an
accurate conditional count teacher and an effective H-only learner.
Risk here is for a new draw from the stated reference law with the fitted state
fixed, not a declaration that reused fitting supports are independent evaluation.

The curriculum's final raw-only phase changes the objective target back to m.
It does not guarantee a finite nonconvex trajectory forgets harmful early
features or reaches the direct optimum. The full schedule is part of the
algorithm, not an interchangeable denoised-label preprocessing step.

## 3. Panels, masks and weighting cannot be repaired by the theorem

The statements above use one common observed vector and conditioning law.
For the practical teacher panels use an availability indicator a_psg fixed by
the appropriate teacher's fitting ancestry. A student training entry contributes

 M_psg [(1-alpha a_psg)(f_psg-Y_psg)^2
                  +alpha a_psg(f_psg-Tbar_psg)^2]/n_obs,p.

Unavailable teacher targets are omitted before arithmetic; no zero pseudo-label
and no additional denominator enter. Coordinatewise versions of (R1)-(R3) apply
on their declared observed population. Arbitrary gene-dependent availability
does not inherit the complete-vector all-contrast covariance contraction.
An outcome-dependent observation mask still changes the target unless its
selection is modeled/ignorable; these derivations do not identify missing truth.

If patients are sampled uniformly and support s in p is sampled with known
pi_p(s)>0, use the entry sum divided by n_obs,p*pi_p(s). Taking a mean over
available genes in each support first changes the target when masks differ.
This same sampling contract applies to raw-only and mixed-target training.

## 4. Keep the image-query route computationally distinct

CMQR's genuine change is the differentiable path

    positioned image tokens -> preliminary native gene means
      -> predicted group state -> subsequent image/gene queries
      -> final native gene means -> task gradient to local image blocks.

All internal count states are generated from H during both training and
deployment. Group labels alone merely change a quadratic error metric. The
group state conditions image computation while individual gene paths avoid a
mandatory low-rank positive profile cone. Only the preprojection group latent
has unit norm; a trainable projection is not a hard bound on the injected update.
No safety claim is attached to that normalization.

The complete alternative is the same adapted direct gene-query mean model
trained through the complementary count targets and the raw terminal phase.
It does not also require CMQR feedback. Keeping these paths separate lets
internal development identify what each one changes, without constructing a
stack of all source mechanisms.

## 5. Next implementable contracts, without another experiment

| Object | Input -> output | Crucial invariant |
|---|---|---|
| Native image token encoder | Pixels/geometry + saved prefix/adaptation -> positioned local tokens | Late weights really receive native task gradients; cached final tokens cannot replace them |
| Continuous gene-query predictor | Tokens/context/gene IDs + fitted grouping/scales -> native means | Self-generated history only; complete provisional group state before query chunking |
| Complementary teacher | Fitting H and one integer half-count vector/mask -> other-half mean | No original unsplit count input; same half-count units in both directions |
| Out-of-fold target builder | Patient-fold teacher + fitting complementary splits -> SUM targets/availability | Every teacher ancestor excludes that target patient; split views do not add patients |
| H-only student | Image/geometry + fitted state -> native captured-count means | Teacher/count/split artifacts absent from the deployment graph |

The next source work, when undertaken, should implement one coherent contract
path with the same direct adapted predictor as its complete comparison. The
immediate intellectual question is how finite teacher quality and molecularly
conditioned image reads change upstream learning under sparse patient-level
supervision. Internal analytic counterexamples and equation/interface revisions
have already changed the construction. No real card or dataset run follows
automatically from this refinement, and no old source/cap/metric is reopened.

The bound and interface design are deductions, not scientific efficacy or
novelty evidence. Source facts and access gaps remain in the pinned source
packets. No new clinical/fine-resolution/identifiability claim is made.
