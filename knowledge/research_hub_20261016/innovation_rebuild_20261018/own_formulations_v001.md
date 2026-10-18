# Native molecular learning from H&E: internally revised complete formulations

2026-10-18 / D253-D254 / critical construction helper `/root/paradigm_construction`.
Status: COMPLETE_STOPPED mathematical construction; root review corrections
incorporated; no final mainline selection.
Sole repository: `C:/Users/fsy/Desktop/VirtualST_Methods`.

## 1. The problem and the changes being constructed

The useful problem is learning a transferable native captured-count predictor
from sparse paired H&E/RNA supervision and few independent patients. A predictor
must learn which image distinctions matter to which molecular outputs, while
respecting the information and count scale actually available at deployment.
The intended improvement is paired-data efficiency and native expression accuracy;
the present packet supplies a complete construction and deductions, not measured
improvement. A new biological theorem or an unprecedented component is unnecessary.

Two substantial mechanisms are developed separately:

1. **Continuous molecular query refinement (CMQR):** native molecular predictions
   become continuous, H-only states that direct a second look at trainable local
   image tokens. Gene-group states share computation, while direct gene paths
   retain individual native count outputs. The change is upstream task learning
   and ordered, molecularly conditioned image computation.
2. **Complementary conditional count teaching (CCCT):** a training-only model
   predicts each complementary count split from the other plus H. The sum of its
   two ideal predictions has the same H-conditional mean as observed counts and a
   smaller-or-equal conditional covariance. This changes the supervision supplied
   to an adaptable H-only student. The ideal identity, finite teacher error and
   actual student learning are different objects.

They are alternative complete routes, not a prescription to stack them. A direct
adapted token mean predictor is essential to both and remains a credible complete
method. CMQR is less dependent on estimating an auxiliary RNA teacher. CCCT has a
particularly explicit mathematical bridge but requires additional fitting across
patients. Final scientific mainline and material scope remain user-owned.

### Actual previous feedback

`native_transfer_actual_result_v001.json`, card
`183ba81fb09b702a6ed339292439f7f83b5d7c9edd568af6e5ffda15b298b5df`, source
`24d1471eee84c10d1c5b9dcb15c22c136a904888134be76549147a49f5f13083`,245pins:
fixed mean-case-relative primary **-2.6673857766959053%**; meta/ERM
**+0.5563527613547783%**; meta/ridge **-3.645469404024562%**. The absolute
case-mean MSE128.132468 versus133.425234 does not replace that failed primary.
The20wrapper fits returned, including20accepted updates per meta/ERM fit;855
quadratic core solves had no reported inner failure. The final meta between-case
coefficient reached its lower bound. Its episode training risk improved from
416.688889 to386.611623, not a certificate of outer optimality or transfer.

The failed construction is a frozen-H, fitting-span, output-coupled linear
estimator with excluded-patient learning. Its full signed quadratic solve was
not an expressive image learner. Nevertheless, earlier native001/002 DID adapt
late image tokens. Those trajectories were short and time-limited; the older
four-step BP had lower absolute MSE in all four cases than repaired native002.
Thus the project evidence neither establishes absent H signal nor supports
claiming image adaptation is entirely untried. Recent fixed-H failures, earlier
finite optimization uncertainty and source/count uncertainty coexist.

## 2. Common target, lawful inputs and observation semantics

For patient p and native support s, let H be the actual image pixels in the
declared local/context protocol, Gamma the lawful geometry/assay protocol, and
Y_s in R_+^G the observed captured-count vector on a fitting-defined gene panel.
The target is

    mu*(H,Gamma) = E_*[Y_s | H,Gamma].                           (1)

The star fixes the admitted source population, patient weighting and native
support-selection protocol. It is not absolute molecules or a recovered cell
state. New images supply H, Gamma and the persisted trained predictor. They do
not supply target RNA, its realized total count, RNA teacher codes, fitted
target-patient calibration or a patient-ID embedding.

Let M_sg mark genuinely observed entries, including measured zeros. Missing
payloads are removed before arithmetic; NaN multiplied by zero is not masking.
Patient-equal observed-entry raw risk is

    R(mu) = (1/P) sum_p [sum_(s,g) M_sg (mu_sg-Y_sg)^2 / n_obs,p]. (2)

The precise observed-mask risk is authoritative for the finite algorithm. To
interpret its population minimizer as (1), require the assay/design mask and
selection weights to be ignorable for Y conditional on lawful inputs, or define
the target explicitly on that observed population. Outcome-dependent QC and
unknown missingness do not disappear under either construction. A target-RNA QC
mask is not silently added as a deployment covariate. Teacher identities below
apply to an actually observed vector and its declared conditioning; they do not
impute nonexistent observations by treating missing genes as zero.

Gamma contains native support IDs, image coordinate transforms, physical scale
where established, and fixed context inventory. With the present unresolved
capture kernel, use the declared pitch-square image-bag convention. A smaller
token is a computational element, not a measured cell. Keep support shape and
units fixed; no arbitrary resolution transfer, cross-assay rescaling, physical
count additivity or fine truth is claimed.

All fitted panels, gene means/scales/grouping, image adaptation, teacher models
and stopping rules are rebuilt inside the outer fitting-patient boundary. Case
aliases are grouped by actual patient. Four independent patients do not become
more independent through many spots, image views, gene groups or count splits.

## 3. Internal construction record: changes made before any experiment

| Stage | Completed proposal | Challenge | Actual repair |
|---|---|---|---|
| A0 | Trainable local tokens, coarse count/gene states, coarse-to-fine gene decoder, true previous group counts in fitting | Greedy categorical outputs estimate modes; true group history changes inference information; separately estimated total and fraction need not multiply to the mean; group bottleneck restricts rare genes | A1 uses continuous means, only self-generated H history, individual gene bypass and final direct raw-mean loss |
| A1 | Continuous gene groups with sum supervision and a second image query | Sum losses alone are a PSD reweighting of residuals; wrong groupings erase opposing genes; H-only feedback creates no information; naive G-by-G gene attention is expensive | A2/CMQR uses group states to change which local evidence is read, normalized group states plus unconstrained leaf paths, sparse group membership, equal-depth flat and no-feedback controls, raw-only terminal training |
| B0 | RNA autoencoder or privileged latent matched by an image student | E[t(H,Y)|H] need not be E[Y|H]; nonlinear decoding of a mean latent is not the integrated mean; latent or library inputs unavailable at inference | B1 replaces arbitrary latent targets with count-space conditional targets, retaining a direct native anchor |
| B1 | A single split teacher E[B/(1-r)|H,A] | Mean identity is valid for any count law, but one-sided target variance can exceed raw Y; Poisson is unnecessary for the mean identity and cannot be assumed | B2/CCCT predicts both complementary directions and sums unscaled complementary means; the projection calculation gives a distribution-free ideal covariance identity |
| B2 | Ideal complementary target teaches the H-only student | A compressed/no-H teacher need not retain H-conditional means; finite teacher error and few-patient fitting can dominate | B3/final CCCT explicitly conditions teachers on full lawful H, cross-fits all teacher ancestors, keeps an observed-count anchor, quantifies bias and finishes with raw-only training; no finite no-harm theorem |

The table records actual mathematical revisions in this packet. No intermediate
source version, fitting run or efficacy result exists for these formulations.

## 4. CMQR: a complete image-to-native-mean computation

### 4.1 Retained image state and native support use

Tokenize the local native image bag into positioned tokens. Use a pretrained
prefix F_0 and trainable late image blocks F_phi:

    T_s = F_phi(F_0(H_local,s)),     T_sj in R^d.                (3)

The prefix may be frozen and cached only at its actual block boundary. Cached
final tokens cannot stand in for a changed F_phi. One selected late transformer
block is a concrete minimum; the exact backbone/block identity is persisted and
may be chosen for a future source implementation without claiming runtime here.

For cost, retain image-only neighbor/context prefix tokens K_s from a fixed
H-only inventory, and train a small context encoder C_psi(K_s,Gamma). A context
inventory is fixed independently of RNA and prediction minibatches. The old
16-support context protocol can be reused if the eventual study retains that
same sampled setting; whole-slide access is a material input change, not assumed.
Context omission has its own flag. Patient/source labels are never embedded.

Let A_sj>=0 be declared token membership/area weights, a_s=sum_j A_sj>0 and
pi_sj=A_sj/a_s. Use pi in a support-aware attention operator:

    Att_s(q,T)=sum_j alpha_sj(q) W_V T_sj,
    alpha_sj(q) proportional to pi_sj exp[(W_Q q)^T W_K T_sj/sqrt(d)
                                        + b(Gamma_sj)].        (4)

Zero-weight tokens are excluded. This is a geometry-conditioned feature read,
not an allocation of molecules. The native count output below is direct; it
need not be additive over hypothetical subdivisions. Include support geometry
and log a_s as model inputs when supports vary lawfully. Do not multiply a
learned count by a guessed physical area or divide the target by a query RNA total.

### 4.2 Fit-defined molecular grouping, without an output cone

For the current outer fitting boundary, fit the gene panel first. Compute
u_psg=log1p(Y_psg) minus that patient's observed log1p mean for gene g.
For each gene pair, take the cosine of their u vectors on common observed
supports within each patient, then average these contributions over all P
fitting patients. Fewer than two common supports or a zero norm contributes0
and is flagged; it never silently changes the patient denominator. Use
distance1 minus this average similarity. These are computational similarities,
not biological programs or an asserted positive-semidefinite kernel.
Use deterministic average-linkage agglomeration with lexical gene-ID tie-breaking;
cut at K=ceil(sqrt(G)). Save memberships and the complete fit provenance.

B_kg=1 for membership g in group k,0 otherwise. Every gene belongs to exactly one
group. The grouping never replaces leaf predictions and never imposes a positive
profile cone or equality of group members. Fitting-patient centering reduces
obvious global scale dominance in this *grouping computation* but may discard
real between-patient structure; no invariance or biological nuisance claim follows.
An ungrouped equal-depth decoder is a serious alternative if this grouping is
uninformative. No dendrogram topology is a scientific output.

Define q_g=[sum_ps M_psg Y_psg/n_obs,p]/[sum_ps M_psg/n_obs,p],
requiring a positive denominator. This is the constant predictor minimizing (2)
for that gene. Fit positive input scales c_g=max(1,q_g)
and c_k=sum_(g in k)c_g. They scale self-generated count features only. Raw
native risk keeps its own original gene weighting. Gene IDs index trainable
embeddings e_g; no unseen-gene zero-shot prediction is claimed.

### 4.3 The actual two-read forward pass

Let tbar_s=sum_j pi_sj T_sj and c_s=C_psi(K_s,Gamma). Initialize each gene query
with its identity, local summary, context and geometry:

    q_sg^0 = e_g + U_L tbar_s + U_C c_s + U_G geom(Gamma_s),
    h_sg^0 = Block_0(q_sg^0, Att_s(q_sg^0,T_s)),
    ell_sg^0 = b_g + w_g^T tbar_s + w_0^T h_sg^0,
    mu_sg^0 = softplus(ell_sg^0).                              (5)

Block is a residual LayerNorm/feed-forward attention block of fixed width d.
The leaf-specific w_g path permits gene-specific direct response even if group
messages are useless. Softplus positivity is an ordinary parameterization; zero
means occur as limits, and no integer rounding or count cap is used.

Next compute *predicted* group sums and group queries:

    z_sk = sum_g B_kg mu_sg^0,
    q_sk^G = mean_(g in k) h_sg^0 + mean_(g in k)e_g
             + U_C^G c_s + U_z log1p(z_sk/c_k),
    d_sk = Block_G(q_sk^G, Att_s(q_sk^G,T_s)).                  (6)

Each group now gathers image evidence conditional on a provisional molecular
prediction. It does not receive the true group count or a previous RNA token.
Send a normalized message m_sk=d_sk/max(1,||d_sk||_2) to each member. With a learned
H-only gate g_sg=sigmoid(v^T[h_sg^0,c_s]), define

    q_sg^1 = h_sg^0 + U_self log1p(mu_sg^0/c_g)
                      + g_sg U_M m_s,k(g),
    h_sg^1 = Block_1(q_sg^1, Att_s(q_sg^1,T_s)),
    mu_sg^1 = softplus(b_g + w_g^T tbar_s + w_1^T h_sg^1).      (7)

The final estimate is mu^1. The preprojection state m_sk has norm at most1;
the trainable U_M is unconstrained, so the injected update U_M m_sk has no
hard bound or safety guarantee. This normalization is an ordinary conditioning
choice. The individual gene path is not multiplicatively confined by a coarse
total. A gate can learn to
ignore a group; this is an available behavior, not a guarantee training finds it.
All self-conditioning is differentiable with full backpropagation, including
through mu^0, group sums and attention. No stop-gradient, teacher forcing,
categorical argmax or target-dependent query selection occurs.

Every predicted group summary for reporting is B mu^r by definition. There is no
independent coarse head that can contradict leaf sums. The continuous history is
an H-derived internal state, not a sampled latent or a molecular measurement.
Its value is a finite computation/inductive-bias hypothesis, not new information.

### 4.4 Native and group losses, with their exact statistical meaning

At each support, define B_s^obs by taking only rows of B whose members are all
observed at that support. Use a fixed denominator of K for group terms, rather
than pretending that missing group members were zero. In symbols, with e_s^r
denoting masked residuals on actual measured entries,

    R_r = patient_equal_observed_rawMSE(mu^r,Y),
    R_group = (1/P) sum_p (1/n_support,p) sum_s
       (1/K) sum_(k:all members observed) [(B_k(mu_s^1-Y_s))/c_k]^2,
    L_A(t) = [R_1 + eta_0(t) R_0 + eta_L(t) R_local]/c_global^2
                         + eta_G(t) R_group + lambda(t) Omega. (8)

Here c_global^2=max(1, patient-equal observed mean of Y^2) is one global numerical
scale and R_group is already dimensionless. Thus eta_G is dimensionless, without
silently dividing each individual gene's raw loss by its expression scale.
This is an optimization choice, not a change to the reported raw endpoint.
Omega anchors trainable late weights to
their original pretrained values and penalizes new decoder/context weights.
It does not regularize by held RNA.

R_local uses the same equations with the context input absent and an explicit
omission flag. There is direct native supervision on that mode, no forced
agreement with the full-context prediction. It discourages completely unused
local tokens while allowing full context to contribute. It can still conflict
under finite capacity; omitting it is a legitimate simple competing mechanism.

For complete fixed masks, squared linear group scores target B E[Y|H]. For a
single-stage output they simply add B^T D B to the quadratic error metric:

    ||mu-Y||^2 + ||D^(1/2) B(mu-Y)||^2
      = (mu-Y)^T (I+B^T D B)(mu-Y).                            (9)

Thus group labels contain no new observed information, and grouping loss alone
is not a novel estimator. In an unrestricted function class (and ignorable
masks) the raw and group scores have the same mean optimum. In this finite
regularized class they change the projection and gradient emphasis. The actual
structural difference is (3)-(7): native supervision changes local image features,
and predicted molecular summaries change subsequent image reads. Claiming this
mechanism requires a comparison against the same auxiliary losses without those
queries, as well as a matched flat decoder.

### 4.5 Full fitting algorithm and schedule

The following defines a finite algorithm indexed by a prospectively selected
total update count T, learning-rate schedule and wall budget. No real value of T
or server card is released here. This missing resource parameter does not change
which objective, updates and information paths the algorithm uses.

1. Refit panel, c, grouping and all learned preprocessing on fitting patients.
   Freeze the H-only support/context inventories. Initialize new embeddings and
   decoder from one saved seed; set b_g=softplus_inverse(max(q_g,1e-6)), with
   q_g from section4.2. Set final readout weights initially to
   zero and query/attention weights nonzero. The first warmup update therefore
   learns the readout before upstream image learning is enabled; no permanent
   product of two zero factors is introduced. The1e-6 is an initialization
   floor only, never a floor or pseudo-count in the reported prediction/loss.
2. First ceil(.1T) updates: freeze the late image block, train the count decoder
   and context adapter on the full forward (5)-(7). Optimize R_1+R_0+.25 R_local
   plus regularization. Group loss is initially0. Warmup calibrates count scale;
   it is not a separate fitted frozen-feature candidate whose weights are copied
   across outer boundaries.
3. Next updates through ceil(.7T): unfreeze F_phi. Optimize (8), with eta_0
   declining from1 to0, eta_L declining from.25 to0 and eta_G ramping from0 to
   a prespecified fixed maximum then to0. Each step differentiates the actual
   self-conditioned forward, including both local and context paths. Recompute
   adapted tokens; only a truly frozen prefix is cacheable.
4. Last updates through T: optimize final full-context R_1/c_global^2 plus the
   prospectively fixed regularizer. All trainable components remain trainable.
   This makes final optimization explicitly count-mean driven, but finite steps
   and parameter sharing do not imply convergence or generalization safety.
5. Use AdamW with separately declared late-image and new-module rates, one
   global gradient-norm clip, fixed betas/weight-decay and explicit precision.
   A minibatch samples patients uniformly, then support s with probability
   pi_p(s)>0. Its raw-loss contribution is exactly
   sum_g M_psg error_psg^2/[n_obs,p*pi_p(s)]. This is unbiased for (2) after
   uniform patient sampling. Do not first average each support over its own
   observed genes: that changes the target when masks differ. A group-loss
   contribution instead uses its declared support denominator
   n_support,p*pi_p(s), with the fixed1/K factor from (8).
   Every new image backward, decoder unroll and discarded update is charged.
   For small P, aggregate gradients over all fitting patients before an update
   when memory permits, with the explicit1/P and each patient's exact n_obs,p.
   Full-support accumulation then evaluates (2) exactly. This changes the
   estimator's sampling noise, not P.
6. Stop at the fixed schedule/cap or an already-defined fitting-patient stopping
   rule. If using validation for stopping, refit panel/grouping/encoder afresh
   for that patient boundary; no held scoring patient chooses T, branches or
   auxiliaries. Retain the latest complete predictor; a cap is not an optimum.

Only transformations preserving the actual native support, such as a consistent
rotation/reflection of image and geometry, are eligible default augmentations.
Cropping, erased regions and arbitrary stain invariance are not silently given
the original complete-support count. No extra I-JEPA pretraining is included
by default; it would be an independently costed alternative.

### 4.6 Deployment, cost and sharp losing cases

Persist the base encoder identity/license, actual frozen-prefix boundary,
adapted late weights, context encoder and inventory rule, token transform and
geometry conventions, gene panel/order, B,c, all decoder weights, seed/config,
precision and training-patient provenance. Load into a fresh H-only predictor;
execute (3)-(7) once. Gene chunking must produce the same complete mu^0 group
sums before the second read; chunk-local group sums would change the model.
Querying a subset of genes still requires the group's full provisional state
or the complete model pass. No teacher or fitted RNA object is loaded.

For J local tokens, G genes, K~sqrt(G), width d and support minibatch S, cross
attention costs approximately O(S(2G+K)Jd); the shared state is O(S(G+K)d).
There is no obligatory G-by-G full attention or J-by-G positive density field.
Late-image forward/backward and context construction still dominate in some
regimes. Prefix caching trades storage for actual frozen computation; source
decode, cache creation, adaptation and all query passes belong in total cost.
These are complexity expressions, not measured memory or speed claims.

Losing cases: morphology has no count-scale information under the assay; G is
large and weak coexpression makes group messages useless; only a few patients
make learned groups or image adaptation unstable; images already encode every
useful distinction; source/stain shortcuts generalize poorly; the real limitation
is unknown capture variation. A direct adapted MIL can then be better and cheaper.
Two genes with Y_1=1+H,Y_2=1-H have a constant group total2: group-only prediction
loses both signals. CMQR's leaf path can represent them, but discovering that
path remains a learning problem. Feedback can amplify a wrong provisional count;
the H re-read, normalized group state and direct terminal loss address specific
failure pathways without proving an improvement.

Strong complete comparisons are (i) direct adapted native token MIL under the
same image/context budget, (ii) an equal-depth gene-query decoder without
molecular feedback, (iii) CMQR's same grouped losses without group-conditioned
image re-reading, and (iv) frozen-local CMQR to distinguish learned image signal.
They answer different mechanisms and should be selected into one later finite
grouped study, not all launched after this document. TRIPLEX-style adapted target
plus cached context is a relevant direct transfer with our native endpoint.

## 5. CCCT: replace arbitrary RNA codes with complementary count supervision

### 5.1 First construction and the two challenges that changed it

An RNA teacher may expose molecular structure that helps the image encoder learn
from few paired supports. But latent equality trains an H predictor toward
E[t(H,Y)|H]. If t is an arbitrary RNA code, applying its decoder afterward need
not return E[Y|H]. For example, let Y be0 or4 equally likely for one constant H,
and t=sqrt(Y). Squared code prediction returns E[t]=1; squaring returns1 rather
than E[Y]=2. A direct raw loss alongside this auxiliary still gives a compromise
in a restricted shared model, not an automatic unbiasedness theorem.

A more concrete first repair splits an observed integer count:

    A_g | Y_g ~ Binomial(Y_g,r),       B_g=Y_g-A_g.              (10)

For any nonnegative integer count law, E[B/(1-r)|H]=E[Y|H]. Therefore the true
teacher T_1*=E[B/(1-r)|H,A] also has the correct H-conditional mean by the tower
property. This identity does NOT need Poisson sampling or independent genes.
Poisson-mixture sampling is only needed for the further interpretation
T_1*=E[Lambda|H,A] and conditional independence of A,B given Lambda.

However, mean preservation alone is weak. If Y=k deterministically given H,
then T_1*=(k-A)/(1-r) and Var(T_1*|H)=kr/(1-r)>0 even though Var(Y|H)=0.
One-sided count splitting has made the target noisier. Resampling many splits
does not create independent patients, and a high-capacity teacher can memorize
the sampled target. This challenge changes the construction to two directions.

### 5.2 Own deduction: complementary conditional targets

Assume a finite second moment for the actually observed count vector. Let
mathcal H denote full lawful image/geometry conditioning and, where appropriate,
the explicit assay-design/observed-population condition from section2. For a
complete measured panel, mathcal H=sigma(H,Gamma). Define conditional-expectation
operators on L2:

    P f = E[f | mathcal H,A],       Q f = E[f | mathcal H,B].

Because Y=A+B,

    P Y = A + E[B|mathcal H,A],
    Q Y = B + E[A|mathcal H,B],
    T*  = E[B|mathcal H,A] + E[A|mathcal H,B]
        = (P+Q-I)Y.                                           (11)

This target is nonnegative coordinatewise. Its two terms are *unscaled
complementary count means*. At r=.5 one shared teacher can predict B from A and
A from B because the split is exchangeable. Do not sum two doubled means: that
would predict twice the desired count.

The operators P,Q are orthogonal projections. Write R=P+Q-I. It is self-adjoint
and

    R^2 = I - (P-Q)^2.                                        (12)

Both P and Q preserve every mathcal H-measurable variable, hence R does too.
Taking conditional expectations in (11) proves

    E[T*|mathcal H] = E[Y|mathcal H] = m.                      (13)

Apply (12) to centered f=Y-m. For any fixed real gene contrast v, the conditional
L2 projection identity gives

    Var(v^T Y|mathcal H) - Var(v^T T*|mathcal H)
       = E[{v^T(PY-QY)}^2 | mathcal H] >= 0.                  (14)

Equivalently, as a matrix identity,

    Cov(Y|mathcal H) - Cov(T*|mathcal H)
       = E[(PY-QY)(PY-QY)^T | mathcal H] is PSD.               (15)

The conditional version follows because multiplying by an mathcal H-measurable
bounded scalar commutes with the conditional projections; the scalar L2 identity
therefore holds after conditioning. Finite second moments and genuine conditional
expectation operators are essential. P,Q need not commute; independence of the
split views is not used. The identity holds for multigene dependence and also
for other exact complementary decompositions, though (10) is the specific
implementable proposal here.

The operator identity (12) is explicitly established in Foulis, Jencova and
Pulmannova, *Two projections in a synaptic algebra*, Theorem4.3(i),(v),
[original theorem](https://arxiv.org/html/1501.06374#S4.Thmthm4.3).
Equations(13)-(15) are its task-specific conditional-count deduction here.
Noise2Self section3.1 already splits captured molecules into two groups and
learns prediction in both directions. Bidirectional molecular denoising itself
therefore has a direct original source, beyond the abstract projection argument.
Moreover, Noise2Self section4 gives the optimal block-excluded conditional
predictor. Applied to the two blocks x=(A,B), with H as a common condition,
its two outputs are E[A|H,B] and E[B|H,A]; summing them gives (11).
Thus this bidirectional count component directly builds on an existing method;
its summed conditional form is an aggregate special case of the established
prediction principle. No priority is asserted for the sum or covariance
consequence. [Noise2Self original sections3.1 and4](https://proceedings.mlr.press/v97/batson19a/batson19a.pdf).
Its clean-signal denoising interpretation requires additional noise assumptions
that are not imported into generic captured counts. The contribution sought here
is the complete native-count/H-only representation-teaching mechanism, finite
teacher-error handling and useful task improvement. Neither established algebra
nor a task deduction establishes efficacy of estimated neural teachers.

Two checks by reasoning clarify its meaning. If counts are conditionally Poisson
with fixed H-specific intensity, each teacher's complementary mean is constant
given H and T*=m, so the ideal target removes conditional sampling variance. If
Y is deterministic given H, then T*=Y and no improvement is possible. Unlike the
single-direction example, the latter does not add target variance. An unpredictable
RNA-specific intensity can remain in T*: the H-only student still averages it
under (13), and does not recover a target patient's hidden realization.

For any deterministic alpha in[0,1],

    U_alpha* = (1-alpha)Y + alpha T*                           (16)

also preserves m and has conditional covariance no larger than Y. The relevant
operator is (1-alpha)I+alpha R, whose spectrum lies in[-1,1]. Alpha may depend on
lawful H or a fixed gene index for the corresponding scalar claim; a general
gene-dependent diagonal alpha does not inherit the full all-contrast PSD statement
without additional analysis. The proposed training uses one scalar schedule.

### 5.3 Full H conditioning is a real assumption, not notation

A teacher conditional only on a frozen compression Z(H) yields a statement about
E[Y|Z], not automatically about E[Y|H]. The omitted H can contain information
that the student is meant to learn. Consequently, teacher image input must retain
the same full lawful H protocol; its finite architecture is an approximation to
the ideal condition, not proof of sufficiency.

An exact counterexample: H~Bernoulli(.5), Y=H deterministically and r=.5. If a
teacher ignores H, then E[B|A=0]=1/3 and E[B|A=1]=0, symmetrically for the other
direction. Its sum is2/3 when H=0 and1/3 when H=1. The true means0 and1 are
reversed. Including H gives T*=Y. A teacher with a constant compressed Z suffers
the same failure. Cross-fitting cannot repair this population conditioning error.

At finite network capacity, supplying pixels alone does not establish that the
network implements the full conditional expectation. In particular, the trained
teacher may ignore an important image direction. The following error account
keeps that limitation explicit.

### 5.4 Finite teacher error and what the raw anchor actually does

Let a teacher trained on other patients yield

    T_hat = T* + e,
    b(H)=E[e|mathcal H],
    U_hat_alpha=(1-alpha)Y+alpha T_hat.                        (17)

Condition on the fitted teacher state where appropriate. The student's population
squared-loss target is m+alpha b(H). Hence its ideal conditional bias from this
target is alpha b(H), with squared bias bounded by

    ||alpha b(H)||^2 <= alpha^2 E[||e||^2 | mathcal H].        (18)

The teacher's conditional variance also includes Cov(e), Cov(T*,e) and its
transpose; (15) does not bound their sum. The direct-plus-teacher score

    (1-alpha)||mu-Y||^2 + alpha||mu-T_hat||^2

has the same mu-dependent part as ||mu-U_hat_alpha||^2. A direct anchor dilutes
teacher bias; it does not eliminate it. Cross-fitting prevents direct patient
memorization from being advertised as independent teacher performance, but does
not make e unbiased, fix distribution shift or add patients.

This motivates a curriculum whose final objective is direct observed-count loss,
instead of a claim that a finite auxiliary teacher is harmless. The learned
image representation may retain benefit or harm from early supervision. The
terminal raw phase is an explicit repair path, not a theorem that finite training
returns the direct optimum or is no worse than direct learning.

### 5.5 A complete teacher, student and masking specification

Use r=.5. For every actually observed native support, draw A_g~Binomial(Y_g,.5)
and B_g=Y_g-A_g only where M_g=1. No transformed/log counts are rounded back into
UMIs. Reject a count-splitting route if the assay values are not genuine
nonnegative integers; the CMQR/direct route itself accepts nonnegative targets.

The shared teacher f_omega(H,Gamma,V,M) predicts the *other split* in native
half-count units. It has a retained-token image path of the form (3), and one
count token per gene:

    u_g = e_g + F_count(log1p(V_g/c_g), M_g, split_fraction=.5).

Missing tokens have an explicit mask embedding and cannot be used as observed
zeros. Two fixed-width self-attention/feed-forward blocks share information
among count tokens; cross-attention reads retained image tokens and lawful
context. A positive gene head outputs f_omega,g. This is an explicit finite
architecture; it is not the assertion of exact conditional expectation. Teacher
image weights are trained inside their own fitting boundary. Full G-by-G teacher
attention is a real O(G^2 d) training cost, tolerable only for the declared panel;
blockwise attention would be a separately specified approximation.

Fit omega with the symmetric proper native half-count objective

    L_teacher(omega) = (1/2) patient_equal_mean_obs[
          (f_omega(H,A,M)-B)^2 + (f_omega(H,B,M)-A)^2]
          / c_teacher^2 + lambda_teacher Omega_teacher.        (19)

Use c_teacher^2=max(1,c_global^2/4), fitted inside that teacher's boundary,
solely as one numerical scale. It never normalizes the emitted count target.

Both predictions receive their own gradient. There is no inference teacher that
sees held RNA, no input of original unsplit Y, and no RNA-derived query library
normalization. The input V/c is a fit-scaled feature; raw half counts are the
supervised targets. The source-law theorem does not require fitting a Poisson or
NB likelihood. An RNA library predictor is unnecessary.

The H-only student can be the direct adapted token model:

    T_s=F_phi(F_0(H_local,s)),
    h_sg=Block(e_g+U_C c_s+U_G geom, Att_s(e_g+U_C c_s,T_s)),
    mu_theta,sg=softplus(b_g+w_g^T tbar_s+w^T h_sg).           (20)

This is a complete student without CMQR's feedback/grouping. Its token encoder
learns from the targets; a frozen final H cache would not test the intended
representation-teaching mechanism. At deployment only (20) remains.

### 5.6 Cross-fitting and all training updates

For outer fitting patient set F, define K whole-patient folds (leave-one-patient-
out is the explicit minimum proposal when only four fitting patients exist).
For each k, fit f_omega[-k] solely on F\F_k. Every teacher's panel, scaling,
teacher stopping, image adaptation and optional learned transforms use that
same smaller boundary. The student panel is fitted on F. A gene absent from
an inner teacher panel receives alpha=0 for that fold and direct supervision;
it does not receive a zero teacher label. This gene-specific availability means
the all-contrast covariance claim for a common scalar mixture is not asserted
for the practical partially covered vector. Coordinatewise mean/error accounting
and the observed raw objective remain explicit.

1. For each teacher fold, initialize from the same permitted image base and a
   saved seed. Run a finite declared schedule of (19), resampling independent
   binomial masks at each pass. Count two teacher forwards and backwards per
   support pair, every image update, and all K fitted teachers. No query fold
   RNA controls that teacher's checkpoint or transformations.
2. Freeze each teacher. For supports belonging to F_k, use their observed counts
   to form the two complementary views. Save a fixed number L of split targets
   T_hat_l=f_omega[-k](H,A_l,M)+f_omega[-k](H,B_l,M). Their average is the paired
   training label T_bar. L is a prospective compute parameter, not a search over
   lucky splits. These are teacher-derived fitting labels, never held evidence.
   Different target splits reduce Monte Carlo variation only; they do not remove
   systematic teacher error. Explicitly distinguish fitting teacher forwards
   from teacher-gradient updates in cost records.
3. Initialize the student (20), calibrate b_g to the fitted native mean and
   warm up the decoder for the first .1T student updates with raw counts. The
   late image block is frozen only during this short initial calibration.
4. In the next .6T updates, unfreeze the late block and optimize

       L_student(t) = [(1-alpha(t)) R(mu,Y)
                         + alpha(t) R(mu,T_bar)]/c_global^2
                         + lambda(t) Omega_student,          (21)

   When teacher panel coverage differs, the exact per-entry summand is
   M_sg{[1-alpha(t)a_sg](mu_sg-Y_sg)^2
           +alpha(t)a_sg(mu_sg-T_bar,sg)^2}, with a_sg=1 only for an
   available teacher target. Apply that availability mask before touching any
   unpopulated teacher payload; divide by the original n_obs,p, not by the
   number of teacher-covered entries. This is the precise masked version of(21).

   using a scalar alpha schedule that rises from0 to a fixed alpha_max<=.5 and
   then returns to0 by .7T. Teacher states/targets are stop-gradient constants.
   The student never receives A,B,Y,M-derived representations as input. The
   original observation mask controls which outputs are scored; it is not
   concatenated into the student's H input.
5. Last .3T updates optimize direct raw R(mu,Y)/c_global^2 plus the declared
   regularizer, with all student trainable components active. Use the same
   patient sampling, support transformations, optimizer and completion rules
   as section4.5. Finite teacher/student T, L, learning rates and costs belong
   to a future prospective implementation configuration, not this real-run queue.
6. Stopping or alpha_max selection, if used, is nested at the patient level and
   repeats the complete teacher construction within that boundary. A direct
   alpha=0 model must have a comparable permitted fitting opportunity. No held
   patient's RNA, score or library is used to choose the teacher, alpha or phase.
   Do not train one global teacher before the outer split and call it cross-fit.

This schedule deliberately avoids a second latent decoder, a target posterior,
an RNA total predicted separately from fractions, and teacher autoregression at
deployment. The teacher's purpose is a count-space training target for an image
predictor. Its possible data-efficiency advantage is finite-sample learning,
not a change to the Bayes predictor accessible from the same H.

### 5.7 Deployment state, cost and losing regimes

Persist student image prefix identity/adapted weights, count decoder, panel,
geometry/context rule and transforms, plus normal predictor provenance.
Teacher states, count splits and targets belong to separate fitting audit state;
the deployment loader must not require or load them. A fresh process computes
only (20) from H/Gamma. Output remains expected observed native captured counts.

Total cost includes K complete teacher fits, generation of2L teacher predictions
per support, student learning and final source image decoding. K-fold teacher
training reuses many fitting supports across fits; all of that work counts.
The number of statistically independent patients is still P. Teachers with fewer
patients than the final student may generalize poorly; this can outweigh ideal
variance reduction. Raw-only final fine-tuning costs time and can erase the
auxiliary benefit. Large count panels make teacher attention expensive, while
low counts leave little complementary information. Assay/QC and hidden capture
changes remain unresolved by the projection algebra.

Strong comparisons are the same adapted H-only student trained on raw counts,
the same total-budget student with additional direct updates, one-sided split
teaching, and a teacher that omits H as a deliberate mechanism failure. A simple
fit-only count smoother with the same student is also meaningful. Full CCCT versus
frozen-student CCCT distinguishes representation learning from denoising a head's
labels. These are comparison roles for later grouped validation, not a new card.

## 6. Why the other completed alternatives are not combined by default

**Privileged latent alignment.** A dedicated projection can teach image features
while the raw decoder sees all local tokens, as TriDeNT suggests. But the finite
shared encoder can still lose useful H-only features; an H-H route is no
universal no-harm guarantee. CCCT supplies a sharper count-target bridge for the
present question. An alignment model remains a direct established comparator,
not an automatically added auxiliary to either candidate.

**H-conditional latent law.** A posterior q(z|H,Y) and H-only prior p(z|H) with
direct integrated mean anchor are mathematically viable. Inference must integrate
the observation mean over p(z|H); decoder(E[z|H]) is generally wrong. For
Gaussian z and exponential linear decoder, E[exp(b^T z)|H] is
exp(b^T m+.5 b^T Sigma b), rather than exp(b^T m). If scale ell and normalized
profile rho are random, E[ell*rho|H] need not equal E[ell|H]E[rho|H].
This route pays for conditional density/posterior fitting to solve a mean task,
and the earlier joint-lognormal fusion already had poor finite cost/benefit.
It should return only if its law supports a concrete useful additional question;
it is not inserted merely because MultiVI provides a count model.

**A positive atomic field.** iSTAR's map-before-aggregation construction remains
a useful direct transfer when the declared A and support problem justify it.
Here within-support allocation is unidentifiable from the available native sums.
CMQR uses the map to retain and query image evidence, not to assert a fine count
truth. A matched direct MIL predictor is a strong mechanism test. The older
allocation tree's tiny extra increment prevents treating hierarchy itself as
evidence that new group computation will help.

## 7. Source-to-change ledger and reading boundaries

The source helpers' completed packets were read in full:
`spatial_templates.md` and `crossfield_templates.md`. Their companion source
receipts preserve paper versions, exact pins, code locations and access gaps.
This helper additionally reread the exact original source excerpts below; no
downloaded model code was imported or executed. Full original Methods depth is
the source helper's documented depth, not falsely credited as an independent
complete-paper reread by this helper.

| Original source and exact basis | Source fact | Changed task construction here |
|---|---|---|
| iSTAR, DOI10.1038/s41587-023-02019-9; helper accepted-manuscript Methods pp6-11; official3cb0e535; this helper reread hipt_4k.py68-124 and impute.py61-119 | Positioned384-local/192-context features; weak bag RNA supervision of a dense rule; current normalized mean/export scaling differs superficially from paper sum but reconciles for fixed masks | Preserve native membership/position until gene-dependent image reads; permit late image gradients; do not claim native sums identify fine counts |
| TRIPLEX, CVPR2024 Methods3.1-3.5; official58d4c863; this helper reread models/TRIPLEX.py113-232 | Trainable target ResNet49tokens, cached neighbor/global pixels with trainable context; branch MSE and undetached consensus | Allocate adaptation to retained local path with cheaper context; direct local supervision without mandatory consensus; native raw endpoint differs from source normalized/log/smoothed labels |
| GenAR arXiv2510.04315v1 Methods3/Eq1-5/Algs1-2 and selected appendices; official15ed1370; this helper reread multiscale_genar.py580-657,782-905 | Gene identities/scale computation, soft-token KL, true previous-scale training history and argmax history at inference | Continuous predicted group means condition later queries; identical H-only train/deploy forward; direct raw mean target and leaf paths; groups do not claim a consistent joint likelihood |
| I-JEPA CVPR2023 section3; official52c1ae95; this helper reread src/train.py295-337 | Full-image EMA target latent, masked context/predictor, code smooth-L1 versus paper L2 | Transfer the principle of changing a prediction task to teach representation; no default new SSL stage or blind stain/crop invariance |
| TriDeNT2025 sections2.1-2.6; official28317e1e; this helper reread ssl_base.py117-155 | Primary-primary and primary-privileged pairing, branch variance/covariance; reported blank-privileged loss against unprivileged comparator | Keep an independent raw H prediction route; no generic no-harm claim for auxiliary supervision |
| MultiVI Nature Methods2023 generative/inference/training Methods; scvi-tools1.0.0/8646fb5f; this helper reread _multivae.py603-667 | RNA library is encoded from RNA; modality masks and normalized versus rate outputs matter | Every deployed quantity must be H-derived; no copied RNA library input, all-zero-as-missing rule or product-of-marginal-means scale construction |
| Molecular Cross-Validation officialf757d491; helper README/selected code only; this helper reread util.py108-169 | Binomial count splitting and optional finite-population overlap adjustment exist | Exact complementary counts without an invented acquisition fraction; derive the two-direction target using general conditional projections, not an assumed independent Poisson pair |
| Noise2Self, PMLR97/Batson and Royer2019, section3.1 PDFp5 and section4 PDFp6; this helper directly checked the original molecule-splitting and conditional-expectation passages after root prior-art feedback | Captured molecules split into two groups with prediction in both directions; optimal block-excluded squared-loss prediction is conditional expectation | Direct foundation for bidirectional count denoising; transfer it to H-conditioned native-count supervision of an adaptable H-only student with fully nested ancestors, finite-error accounting and curriculum; no priority for splitting/bidirectionality/sum |
| Foulis, Jencova and Pulmannova, arXiv1501.06374v1, Theorem4.3(i),(v); directly read original theorem | (P+Q-I)^2=I-(P-Q)^2 is established projection algebra | Apply it conditionally to observed counts for(15); no claim of inventing that operator identity |

Original links for these specific facts:

- [iSTAR retained-token source](https://github.com/daviddaiweizhang/istar/blob/3cb0e5352a86df337f41c5841d0808da0003457b/hipt_4k.py#L68)
  and [native bag training source](https://github.com/daviddaiweizhang/istar/blob/3cb0e5352a86df337f41c5841d0808da0003457b/impute.py#L61).
- [TRIPLEX paper-period training/forward](https://github.com/NEXGEM/TRIPLEX/blob/58d4c863c5fe045ea0d07dd3ee50b2cd7584f7cb/models/TRIPLEX.py#L113)
  and [original CVPR paper](https://openaccess.thecvf.com/content/CVPR2024/html/Chung_Accurate_Spatial_Gene_Expression_Prediction_by_Integrating_Multi-Resolution_Features_CVPR_2024_paper.html).
- [GenAR original v1](https://arxiv.org/html/2510.04315v1)
  and [exact loss/training source](https://github.com/oyjr/genar/blob/15ed137010f97dcfc3a203ea924562125a52629d/src/model/genar/multiscale_genar.py#L580).
- [I-JEPA formal paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Assran_Self-Supervised_Learning_From_Images_With_a_Joint-Embedding_Predictive_Architecture_CVPR_2023_paper.pdf)
  and [actual training source](https://github.com/facebookresearch/ijepa/blob/52c1ae95d05f743e000e8f10a1f3a79b10cff048/src/train.py#L295).
- [TriDeNT formal article copy](https://eprints.gla.ac.uk/350384/2/350384.pdf)
  and [pair/branch losses](https://github.com/lucasfarndale/TriDeNT/blob/28317e1e91368780ad219abb05f3afc1717381b6/ssl_base.py#L117).
- [MultiVI original Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC10406609/)
  and [contemporaneous RNA/library path](https://github.com/scverse/scvi-tools/blob/8646fb5fe2867f26f17551df54855acb369820c5/scvi/module/_multivae.py#L603).
- [Molecular Cross-Validation splitting source](https://github.com/scottgigante/molecular-cross-validation/blob/f757d491b8f1548304f3048a28bae666ea7e8b90/src/molecular_cross_validation/util.py#L108).
- [Noise2Self original paper, sections3.1 and4](https://proceedings.mlr.press/v97/batson19a/batson19a.pdf)
  and [two-projection original Theorem4.3](https://arxiv.org/html/1501.06374#S4.Thmthm4.3).

The inaccessible2026 GenAR journal Methods are not treated as read; its v1/code
discrepancies persist. HESpotEx main Methods remain an access gap and its available
code/supplement supplied only a bounded latent-alignment example. MCV original
full paper was not accessible to the source helper, so no paper-level gain or
exact historical identity for CCCT is asserted. No novelty search is complete.

## 8. What is intellectually complete and what still requires judgment

Both candidates now specify target/units, legal inputs, observation/support use,
model state, exact objectives, gradient paths, fitting phases, H-only inference,
persistence, finite-data/cost limits and strong simple competitors. The internal
revisions repair specific contradictions before any new implementation. CMQR
changes representation and conditional computation; CCCT changes the molecular
teaching target with an explicit ideal identity and finite-error account.

The mathematical frontier is now substantive: whether group-conditioned re-reading
can use sparse paired data better than an equally trained flat decoder; whether
estimated complementary teachers retain enough of the ideal variance reduction
to help an adaptable image student with few patients. Source facts and algebra
cannot answer those empirical questions. The count covariance identity does not
grant an assay model, cell truth, calibrated uncertainty, unseen-patient efficacy
or a journal claim.

Before a later implementation, root can choose the coherent mechanism to mature
further and settle ordinary resource/configuration details. The next narrow
mathematical review concerns masked-target interpretation, group-loss weighting
and finite teacher conditioning, not a broad test campaign. No new source/test
queue, scientific card, fit, array/original-data access or server invocation is
authorized by the existence of this packet. All old failures and pins are retained.

The completed record does not choose a mandatory experiment count, scalar
novelty score, final mainline or a larger dataset/compute campaign. Future finite
T/rates/width/teacher L are prospective implementation parameters. Source version
changes are not experiment triggers.

Root's substantive review corrections are incorporated: exact support-importance
weights under missingness; normalized state distinguished from an unconstrained
projected update; explicit Noise2Self and two-projection foundation credit;
full-H/finite-teacher/panel-mask limits and both adverse analytic examples retained.
No scientific tests or fits were performed. One read-only Git status was used
during required live recovery; no Git writes or other-owned file changes occurred.

STOP: only these two new owned construction records were written. Final SHA256
pins are supplied in the companion JSON and completion report. No further source,
test, fit, server or canonical action is pending in this helper scope.

