# Fixed spatial queries: a coherent second-moment learner and its direct rival

2026-10-16. Hub integration of the first ST/math/clinical packets and an independent
critical mathematical derivation by `/root/moment_query_math`, requested
gpt-6-astra/ultra (runtime unattested). Status: symbolic construction, unselected,
unimplemented, no scientific fit. This is a method note, not a second project plan.
Original-source reading belongs to the domain ledgers; the critical agent did
not independently reread every article. The reference-mean prototype is a separate
candidate; its 29 constructed checks establish computational behavior only.

## Useful operation and measurement object

A candidate research operation is ranking prespecified native-support ROIs by
expected joint molecular-program load from H&E, for research follow-up using
existing paired molecular measurements. Clinical importance and a practically
meaningful ranking improvement remain to be established. It is not a cell-contact,
recruitment, mature-TLS, treatment-response or causal inference operation.

For base count index a=(support,gene), let Lambda be captured intensity and H the
legal image information. A sufficient second-order observation model is

    E[Y | Lambda,H] = Lambda,
    Cov(Y | Lambda,H) = diag(Lambda).

Conditional independent Poisson sampling implies these conditions; the algebra
does not require all higher Poisson moments. For fixed program weights W>=0,
Gamma_i=W Lambda_i, Z_i=W Y_i, and

    T_ip,jq = Z_ip Z_jq - 1(i=j) sum_g W_pg W_qg Y_ig,
    E[T_ip,jq | H] = E[Gamma_ip Gamma_jq | H].

For overlapping region weights a,b on the SAME base count vector, the correction
is (a^T Y)(b^T Y)-a^T diag(Y)b. Different region identifiers do not make an overlap
disappear. Every count with a nonzero weight must be observed; a missing gene,
row or support is not zero. Selection/weights depend on fixed external choices
or legal H/geometry, with any RNA-dependent choice separately declared.

For a fixed query kernel K, let Q_K=<K,Gamma Gamma^T> and T_K=<K,T>. Then

    E[(f(H)-T_K)^2]
      = E[(f(H)-Q_K)^2] + E[Var(T_K | Lambda,H)].

Independent evaluation squared-loss DIFFERENCES cancel this common measurement
noise. The optimum is E[Q_K|H], not the realized latent query in this one tissue.
Finite risk generally requires fourth-order integrability, not just finite
second moments. Many correlated ROI/edge observations do not create independent
donors. One realization per donor can support population learning with a shared
model; it cannot identify unrestricted donor-specific conditional covariance.

For different native supports the factorial correction is zero. If two programs
are disjoint, same-support cross-program correction is also zero. Thus the
proposed disjoint-program neighbor test trains on ordinary count products.
Correction alone supplies no algorithmic increment in that test. The actual
hypothesis must concern useful query-risk reduction, cross-query sharing or
analytic computational economy versus direct query prediction.

## Capture and model boundaries

If Lambda=C X+A, the query includes capture, ambient signal and their cross terms.
Even a shared scalar capture gives E[C^2 X X^T|H], not biological coactivity.
With general residual measurement covariance Sigma_obs,

    E[T|H] = E[Lambda Lambda^T|H]
             + E[Sigma_obs-diag(Lambda)|H].

Fixed-total multinomial and residual NB dispersion need the appropriate model.
Absorbing extra randomness into a Poisson-mixture intensity changes the meaning
of that intensity. Without the measurement premises, E[T_K|H] can still be a
declared captured-count query, with no latent biological interpretation.
RNA-library normalization, outcome-dependent clipping and count weighting change
the target. An unknown biological versus technical global random-effect variance
cannot be separated merely by adding more within-slide edges.

## Coherence: an exact overlap counterexample and repair

Arbitrary positive lognormal PROGRAM moments need not equal moments of W Lambda.
Take W=[[1,0],[1,1]], program mean mu=(1,2), and lognormal covariance
V=diag(log(4),log(2)). This valid program-level lognormal law has

    M = [[4,2],[2,8]].

The program definition requires Gamma_2=Lambda_1+Lambda_2>=Gamma_1, so
E[Gamma_1 Gamma_2]>=E[Gamma_1^2]. M violates 2>=4. Positive covariance and
positive means alone do not establish a nonnegative gene-level realization.
Necessary constraints include c^T W=0 => c^T mu=0 and M c=0, and appropriate
nonnegative-cone inequalities, as well as M-mu mu^T PSD.

A transparent first slice uses disjoint, measured programs. A nonnegative
right inverse A with W A=I supplies a possible gene-level lift Lambda=A Gamma;
it does not identify true within-program gene structure. To retain overlaps,
place the random field at the gene or nonnegative-factor level instead:

    Lambda_i=B X_i, B>=0, A=W B,
    X_ik=b_ik(H) exp(F_ik-V_ik,ik/2), F|H~N(0,V),
    V_ik,jl=kappa(s_i,s_j) u_ik^T u_jl,
    M^Gamma_ij = A [(b_i b_j^T) * exp_elementwise(kappa_ij U_i U_j^T)] A^T.

A PSD fixed spatial kernel and the Gram factors give a valid V. Taking B=I
restricts the first slice to actually measured target genes without an unpaired
factor representation assumption. A low-rank B reduces cost but adds bias.

The existing mean bridge E[Lambda|H]=B beta(H) does NOT imply realization-level
Lambda=B X. Off-panel second-moment identification requires an additional
second-order/pathwise structure; only with B_Q=R B_A under that stronger model
does M_Q=R M_A R^T follow. The old mean row-space condition cannot be reused as
a second-moment proof. Start with genuinely observed fixed programs.

## Complete minimal learner and strongest cheap comparator

For two fixed disjoint programs and one declared native-lattice query:

1. Fit shared legal-image program means mu_ip=softplus(a_p^T phi_i) using a
   proper mean score, then freeze them. A weighted program sum need not itself
   follow Poisson sampling for that mean-score target.
2. Use bounded loadings u_ip=c tanh(L_p phi_i)/sqrt(r), initially r=1, and
   one fixed PSD kernel. Predict

       M_ip,jq=mu_ip mu_jq exp(kappa_ij u_ip^T u_jq).

   Zero loadings include the mean-product control, but ALL-ZERO initialization
   also kills the loading gradient. Use one prespecified small nonzero
   initialization and retain the zero-loading loss as a valid baseline.
3. Optimize the actual declared ROI/query squared risk

       sum_d w_d sum_R,K w_RK [<K,M_theta(H_dR)>-T_dRK]^2.

   Source/ROI weights and masks are fixed by the contract. Edge-wise loss can
   have a different finite-family optimum and is not silently substituted.
4. Deploy via the saved image transform, means, loadings and analytic moments;
   no target RNA, donor-specific RNA random effect or latent sampling.

The strong direct rival predicts the SAME query residual:

    f_direct(H,K)=Q_mu(H,K)+z_K(H)^T theta,
    theta=(Z^T D Z+lambda R)^-1 Z^T D(T-Q_mu).

z includes an intercept, Q_mu, query image means, and weighted symmetric image
outer products sum_ij K_ij vec(sym(phi_i phi_j^T)). Fit standardization and ridge
choice only inside the fitting boundary. This control can recalibrate mean mass
and use image pair structure. Add a same-input/opportunity direct-query MLP if
attributing a benefit specifically to coherent structure. A global constant
residual can explain capture variance; beating mean products alone is inadequate.

If program means are correct, the mean-product error is precisely the requested
sum of conditional covariances. The candidate must improve predictable ROI
differences or ranking, not merely global count mass. Mean errors can be absorbed
by loadings; report mean and second-moment error separately. A positive-lognormal
family cannot represent every exact zero cross moment at positive means.

STFlow already models a conditional whole-slide joint law, program-space
generation exists, and LLP-MM already uses factorial-moment training in a
different label-count setting. These are literature-worker source findings with
their own version/depth boundaries, not independent reproductions. A future
experiment must compare aligned query expectations from a suitable joint model
when feasible, and always include direct query regression. No theorem or method
priority is claimed from the formulas above.

## Current feasibility and pre-data decision

Clinical packet proposes external disjoint programs {CXCL9,CXCL10} and
{CD3D,CD3E,CD8A,CD8B}. Hub HEADER-ONLY inspection found none in the old128panel;
A1 raw table lacks CD3E, while the other7 raw headers contain all6. No numeric
count rows were read. Receipt: ignored
work/research_hub_20261016/clinical_query_header_receipt.json. Preserve this
program/missingness finding; selecting easier genes or excluding A1 is not an
automatic repair. A new explicit target/panel/mask contract is necessary.

Native images have empirical array-to-JPEG registration, while scanner_mpp and
capture diameter remain unknown. Nominal200um cardinal pitch does not identify
a calibrated physical distance band or cell contact. A lattice-adjacency target
is possible; a scanner-calibrated micrometer target is not currently ready.

Continue construction only with a fixed useful research operation, legal measured
programs, coherent family, explicit measurement interpretation and direct rival.
Current8cases can support adaptive feasibility only. Clinical impact, adequate
signal/count moments, source-wise query gain and independent confirmation are
unmeasured. User chooses the scientific mainline after the complete comparison.


## Frozen-packet critical addendum: mean-preserving atoms and direct-first construction

The final frozen packet's critical_math.md supplies a stricter lognormal
counterexample: Gamma=(B,1-B), B~Bernoulli(1/2), has mean(.5,.5), marginal
variance(.25,.25), cross moment0. Matching those diagonals requires C11=C22=log2;
PSD forces M12>=1/8. The original lognormal readout above remains a restricted
comparison, not the preferred default. Coherent structure on only one AB block
can also reduce to ordinary low-rank bipartite factorization, with no extra
identified operator or guaranteed improvement for one scalar query.

A complete alternative chooses shared H-only atom weights p_r>0 summing to1
and nonnegative a_lr with d_l=sum_r p_r a_lr>0; define v_lr=a_lr/d_l and
Gamma_l=mu_l v_lJ, P(J=r|H)=p_r. Then E[Gamma_l|H]=mu_l and
M_lm=mu_l mu_m sum_r p_r v_lr v_mr from the SAME nonnegative law. Zeros in
atoms allow exclusion. Overlapping programs require base gene-level atoms plus
their fixed linear aggregation. Finite R is a declared model restriction, not
identification of a full joint law from a few moments. Equal atoms a=1 are
stationary in covariance directions, so use a prespecified distinct initialization
and retain collapsed mean products separately. Full derivation/training/deployment/
cost and proof boundaries: knowledge/cross_domain_20261016/critical_math.md.

The immediate minimum is the same-query residual ridge/MLP and strict query
interface. Field sharing or analytic no-sampling cost must beat that direct
construction and aligned STFlow query readouts. Preserve orientation in pair
features; symmetrize image outer products only for a symmetric query. Query-label
granularity/opportunity must match the field, including any additional diagonals.
No scientific fit, new clinical gene panel or final mainline follows from intake.
