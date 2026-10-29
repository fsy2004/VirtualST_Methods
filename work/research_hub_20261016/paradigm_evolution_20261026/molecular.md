# Molecular formation alternatives with complete predictive operations

2026-10-26 / D392 / scoped scientific construction. Owner: molecular_paradigms. This file alone is worker-owned. Proposals, derivations and source facts are distinguished below. No actual image/array, encoder, fit, test, installation, download, server or canonical/source/Git mutation. Scientific gain is unmeasured. Live PLAN18.3 supersedes the dispatch's18.2 label; eb41d58 is the supplied implemented representative identity, not an independently checked pin here.

## Common contract and actual restriction

Lawful query: H, declared relative image geometry/atom areas, local/context features and assay C. Training alone: native integer Y, observation mask and source/group identity. Atoms are integration units, not identified cells. Pitch200um does not identify JPEG mpp, diameter or registration. Actual feature producer remains unresolved. All alternatives below produce positive atom amounts F_ag and lambda_ig=sum_a C_ia F_ag, followed by the same conditional Poisson observation. Unknown capture efficiency remains in fitted assay-aligned units. No target library, posterior or counts enter query.

Read current AGENTS, PLAN/STATE, model policy, innovation, scientific-brainstorming and construction-learning; CONSTRUCTION Sections1-10 and COMPUTATION; core.py full operative implementation. Reused molecular_foundation and theory_transfer at their declared fresh/inherited depths; searched reading_index and history.jsonl for stock, occupancy, feedback and memory, reading the historical metadata synthesis and relevant row90. This is not a fresh reread of92 methods. Prior D170 teaching, PMRI nonlinear averaging, NTRI receiver-sender blocks, XFuse/support aggregation and sCellST weak supervision remain foundations, and all recorded negatives remain unchanged.

Current core produces t=Z(pE), receiver r=pR, a finite-volume field, x=gamma*r*c and omega=(1,x)/(1+sum x). It then contracts Z*p_s*omega_k with positive B_skg. Consequences that matter: (i) a single abstract site permits only one active channel, so joint occupancy is absent; (ii) emission does not depend on the newly induced response, so tissue response is feedforward; (iii) RNA stock is a function of one current state, with no differential retention of prior production; (iv) independent Gaussian atom innovations omit H-conditional shared environmental fluctuations, though deterministic whole-image features could still correlate their means. Each is a specific restriction, not a demonstrated cause of previous failures.

## M1. Combinatorial response before native capture — strongest immediate replacement

### Full object

Retain the entire existing random Z,p -> sender/receiver -> field/contact -> x chain. Replace the exclusive occupancy space by a declared finite legal configuration set Q subset {0,1}^K, always including0 and all singletons. q denotes abstract simultaneous active channels, not a promoter sequence or named receptor. For each composition state s define bounded symmetric interaction coefficients J_s,kl (zero diagonal). At atom a use J_a,kl=sum_s p_as J_s,kl, preserving state dependence. Define

    log w_aq = sum_k q_k log x_ak + sum_(k<l) J_a,kl q_k q_l,
    omega_aq = softmax_q(log w_aq),
    b_aqg = sum_s p_as B_sqg,
    F_ag = Z_a sum_q omega_aq b_aqg.

B_sqg is strictly positive; normalize by the mean over(s,q) of gene sums. E/R retain their positive column-sum gauges and gamma remains free. Z->cZ, B->B/c, gamma->gamma/c leaves F invariant, so the existing common scale gauge still applies. J is dimensionless interaction preference, not identifiable binding free energy. At exactly x_k=0 any configuration with q_k=1 has weight0; use an explicit masked log implementation and0*log0=0 convention rather than an artificial exposure floor. With the current positive self-field x is positive, but a future contact-only control can reach zero.

The exclusive old model is exactly Q={0,e1,...,eK}, irrespective of J. Full Q permits independent activation (J=0), cooperation (J>0), and partial exclusion (J<0). For K=2, weights are1,x1,x2,exp(J)x1x2. A high B_11,g with low other profiles produces a joint-input response. In the independent case its joint occupancy is x1*x2/[(1+x1)(1+x2)], so one strong input cannot replace the absent other. The old (B0+B1*x1+B2*x2)/(1+x1+x2) cannot produce a response whose limits are low on each single-input axis and high only when both go to infinity: axis limits fix B1/B2 low and the joint limit remains their convex combination. This is an algebraic changed capability at fixed sender/exposure variables, not a blanket expressive-separation theorem for arbitrary upstream networks.

### Learning, derivatives and finite computation

Use the current Gaussian q/prior and group-normalized ELBO+rho prior-native mean risk unchanged, with the new F inside every q/prior sample. For atom covector G_ag=sum_i C_ia(1-Y_ig/lambda_ig), let d_aq=Z_a sum_g G_ag b_aqg. Then

    dL/d log w_aq = omega_aq*(d_aq-sum_v omega_av d_av),
    dL/d log x_ak = sum_q q_k*dL/d log w_aq,
    dL/d J_s,kl = sum_a p_as sum_q q_k q_l*dL/d log w_aq.

Composition gradients include J_a's p dependence as well as receiver, sender and B paths. Propagate log-x covectors through x and the complete existing field adjoint, and through the normalized profiles. J=Jmax*tanh(rawJ) gives a finite declared family; Jmax and Q are saved prospective settings. No sampled discrete q, Gumbel relaxation or latent dimension increase is needed: enumerate Q exactly and Rao-Blackwellize occupancy.

For Qsize=P, arithmetic is O(A*P*K^2 + A*S*P*G) per joint draw plus unchanged field/capture cost. K=3 has8 configurations instead of4; K=8 has256 and is already a material increase. Finite implementation explicitly caps K/P, chunks genes/configurations and records actual configurations/field work; do not call exponential enumeration scalable for arbitrary K. Train for saved finite q/global budgets, terminal-state transaction and independent MC risk branches as currently specified. Query draws w from H prior, performs full configuration sum and capture, then averages. Persist Q ordering, J bound/parameters, expanded B, all existing feature/geometry/gauges and finite budgets; omit q from deployment.

### Challenge and repair

Free B_s,q,g grows exponentially and can memorize sparse groups. Two complete parameterizations should remain explicit alternatives: the full table above for small K, or structured positive profile B_sqg=softplus(b_sg+sum_k q_k D_skg+sum_(k<l)q_kq_l V_s,kl,g), followed by the same global normalization. The latter keeps signed regulation with positive output and O(SK^2G) parameters, but is a restricted family, not an exact compression of every table. Begin with small fixed K and all legal configurations rather than pruning configurations using held outcomes.

Gene-specific occupancy could be needed, but simply adding G separate partitions destroys cross-gene sharing. Shared small program-specific partitions are an alternative, not a mandatory module. Current M1 instead learns gene-specific responses to shared configuration while keeping the tissue-state computation coherent.

Closest controls: current exclusive occupancy with the same H/latent/field; independent multi-site J=0; generic positive MLP of(p,logZ,x) with equal information/parameter/work; ordinary multi-head gating. Useful hypothesis: compositional context responses are learned with fewer examples than a generic head. Losing regimes: effectively exclusive channels, weak interaction signal, too few independent groups, or generic head already representing useful synergy more efficiently. This is a tractable change of formation law, not a claim of recovered mammalian cis regulation.

## M2. Finite RNA-stock history with shared low-dimensional innovations

### Full object and why it differs

Instead of equating current response with surviving stock, represent a conditional distribution over L abstract production stages. Let xi in R^R be shared scene/coarse-region Gaussian innovations and epsilon_a in R^S atom innovations; use the SAME epsilon_a across stages:

    w_a,l = m_a,l(H) + U_a,l(H) xi + diag(s_a,l(H)) epsilon_a.

This is an explicit conditional history prior, not an observed trajectory. Dimension is R+A*S, not L*A*S. Each stage maps w through complete existing formation to P_a,g,l>0. For the logmass mean correction subtract half its marginal variance including both U and s, so each stage's expected Z respects A*delta_l. Different gene retention classes j have fixed ordered rho_j in[0,1) and learned nonnegative gene weights alpha_gj summing1:

    S_a,g,j,0=P_a,g,0,
    S_a,g,j,l=rho_j*S_a,g,j,l-1+(1-rho_j)*P_a,g,l,
    F_ag=sum_j alpha_gj*S_a,g,j,L.

P,S,F are assay-aligned atom amount intensities. Stages and rho are dimensionless representation coordinates; no days, RNA velocity or molecular decay rate is inferred. This recurrence is the exact exponential survival convolution for piecewise constant birth intensity scaled to its steady-stock units, but here its use is a predictive assumption. It ensures positivity and preserves a constant production profile exactly, independent of L. Initialization uses P0 to avoid an arbitrary empty-stock transient. Capture occurs after retention, once.

The operation allows genes to retain different mixtures of earlier morphology-compatible formation states. It can change the mean because stage-dependent nonlinear sender/receiver states differ before retention. If P_l is stationary with the same marginal mean for every l and alpha is fixed, E[F]=E[P] exactly; then added history changes covariance only and offers no oracle mean advantage. If all stages are identical it collapses exactly to the static operator. A flexible static prior+decoder can represent the final-stock law; history's proposed value is structured parameter sharing, not extra information.

### Complete learner and query

Place independent Gaussian p(xi,epsilon|H) in base innovation coordinates; equivalently standard normals with learned deterministic m,U,s in the decoder. A training diagonal Gaussian q over these same base coordinates uses native Poisson(CF) and analytic KL to standard normal. q/global steps, independent prior risk branches and group weighting follow the current schedule. Reparameterized draws carry gradients through all L formations and the stock recurrence; dS_l/dS_l-1=rho, dS_l/dP_l=1-rho, dS_l/drho=S_l-1-P_l. If ordered rho are learned, use positive cumulative spacings mapped into[0,rhomax] and save rhomax; fixing an ordered prospective bank is more parsimonious. Learning a gene's mixture does not identify its half-life.

Deployment samples only H-conditioned base innovations, computes all stages and stocks, captures once, and averages. Persist m/U/s networks, L, retention bank, alpha, basis/stage ordering and base family. q is training-only. Cost multiplies field/formation by L; stock streaming costs O(A*G*J) memory but exact training gradients require stored/recomputed stages and counted recomputation. Finite unroll is the declared model, not a truncated physical-time solver.

### Repair after peer challenge

Morphology peer correctly noted H has no fast RNA trajectory. Shared coarse morphology state can constrain slow structural context; history is conditional uncertainty. Do not reconstruct one q history and regress its coordinates to H. Learning peer's posterior-as-proposal or direct observable-law score can target the resulting native law without pretending q coordinates are truth. No historical labels are added. Given one snapshot/few groups, M2 is less immediately compelling than M1: its additional low-dimensional history can still be unidentifiable and may merely spend capacity on invisible nuisance. Its direct comparator is a static conditional latent decoder with the same total parameters and noise dimension, plus a same-stage-mean control. The retained construct supplies a genuine stock operation, while the counterexample above prevents mistaking richer noise for useful mean prediction.

## M3. Response-to-emission feedback as a finite positive tissue circuit

Current emission is t=Z(pE), independent of induced occupancy. Replace a one-pass circuit by a finite T-step recurrence in bounded response state y_a in[0,1]^K. Initialize y0=0. Set density d_a=Z_a/A_a and bounded emission

    s_a,k(y)=dmax * sigmoid(b_a,k(w,H)+sum_l V_kl*y_a,l),
    t_a,k(y)=A_a*s_a,k(y),
    c(y)=eta*J*s(y)+(1-eta)*(D_A+tau*L)^(-1) D_A*s(y),
    T_a,k(y)=sigmoid(a_a,k(w,H)+beta_k*r_a,k* c_a,k(y)),
    y_(n+1)=(1-h)*y_n+h*T(y_n), 0<h<=1.

Use b=log(d/(dmax-d)) only if d is bounded; instead retain an unrestricted learned b depending on log d,p,H and declare the bounded sender a changed model. Receiver r is bounded because normalized positive R and simplex p give r<=1. Signed V permits suppressive or amplifying feedback while every emitted intensity stays nonnegative. Define omega from(0, y_T) with a softmax, or use M1's declared configuration law with x=y_T/(1-y_T); choose one explicitly. Then F=Z*sum_s,q p_s omega_q B_sqg and lambda=CF. Sender bounding does not bound output RNA: Z remains positive/free.

The density Green map P=(D_A+tau L)^(-1)D_A is positive and P1=1, hence has infinity-operator norm1; normalized contact J has norm<=1. Sigmoid is1/4-Lipschitz. Therefore ||DT||infinity <= beta_max*dmax*||V||infinity/16 (using r<=1). Enforce this <c<1 by a row-sum parameterization of V and bounded beta. Then the damped map contracts with factor1-h+h*c, has a unique fixed point, and the finite iterate has a geometric fixed-point error bound. This is a predictive stability theorem under the stated bounds, not tissue equilibrium truth. If stronger noncontractive/bistable behavior is wanted, keep a declared finite T-step model and abandon uniqueness claims; do not select an equilibrium post hoc using RNA.

Train the entire finite T recurrence through the native likelihood and current q/prior risk schedule. Autograd must retain every recurrent state and each current field solution; existing first-order implicit field derivatives can be used within each step. Do not apply an equilibrium adjoint to finite T without explicitly changing the objective. Query uses the same initialization/T and H-only draws. Persist sender bound, beta/V constraint, h,T, occupancy choice and all base state. Work is T fields plus their adjoints per draw; memory O(T*A*K) plus field saved operands, or checkpoint/recompute counted explicitly. Closest comparison: a weight-tied recurrent GNN with identical inputs/depth, one-pass operator and response-independent sender. Useful capability: multi-hop response-conditioned emission, not just repeated linear smoothing. Losing regimes: true response has no useful feedback, imposed contraction erases switching, bounded senders saturate prematurely or a generic recurrent graph net is cheaper. Prior project equilibrium work is acknowledged; the changed operation here is positive state-dependent formation feeding back into emission before separate capture.

## M4. Shared morphology-compatible environmental state

A smaller alternative to M2 is to replace independent atom priors with a hierarchy. Fixed H-only area-weighted regions define memberships R_ar. Draw shared xi_r and local epsilon_a, then w_a=mu_a(H)+U_a(H)sum_r R_ar xi_r+diag(s_a)epsilon_a. Correct logmass mean by its full marginal variance. Feed the joint sample through unchanged or M1 formation. This creates covariance across separated receivers before nonlinear response, while H predicts its distribution rather than a specific acute condition.

The law is completed most cleanly in base variables with standard-normal p and variational q, retaining analytic KL and full pathwise native loss; prior risk uses independent base draws. Query samples shared xi once per scene and local epsilon once per atom, runs full formation and capture. Persist memberships/region recipe, U, base dimensions and all formation state; no target q. Cost adds O(A*R*S) dense loading or O(nnz(R)*S) sparse memberships plus unchanged formation. A direct correlated-Gaussian/low-rank CVAE is the comparator. This alone is a known conditional latent construction, so its role is a substantive repair of an independence assumption, not a novelty claim. It is favored over unconstrained history if only shared slow environment is needed. Morphology peer's parent-mass splitting may offer stronger tessellation structure; that is a separate full representation choice, not silently interchangeable with this Gaussian field.

## Source-to-operation trace and access limits

Inherited S1/S4 stock/turnover, S6 NCEM, S10 XFuse and S11 sCellST are used only at molecular_foundation/theory_transfer declared depths. Current fresh primary reading:

* Sanchez & Kondev2008, DOI10.1073/pnas.0707904105, https://pmc.ncbi.nlm.nih.gov/articles/PMC2278180/ . Direct page CAPTCHA; targeted primary-index rendering exposed Analytical Model, Fig1 algorithm, state-dependent production, K/R/Gamma definitions and moment-system discussion. Embedded equation images/SI/code unread. Source fact: arbitrary promoter configurations and switching can alter noise separately from mean. Transfer: M1 expands legal configurations; we derive the predictive partition and gradient independently. No bacterial-to-tissue causal identification imported.
* Shahrezaei & Swain2008, DOI10.1073/pnas.0803850105, https://swainlab.bio.ed.ac.uk/papers/pnas08.pdf and https://pmc.ncbi.nlm.nih.gov/articles/PMC2582303/ . Primary-index text included two-stage master equation1, generating-function equations2-5, lifetime-separation assumption and effective fast-variable elimination; direct PDF open timed out. Remaining derivation, SI/code unread. Source fact: elimination requires timescale assumptions and burst laws can differ from naive mean dynamics. Transfer: M2 explicitly models survival weighting and refuses to label static H/counts as rate identification.
* Kumar et al.2015, DOI10.1371/journal.pcbi.1004292, https://pmc.ncbi.nlm.nih.gov/articles/PMC4608583/ . Targeted original Mapping to queueing theory section and introductory burst-distribution formulas read via primary-index rendering; SI/code unread. Source maps birth batches to arrivals and degradation to service-time distributions. Transfer: M2 treats stock as retained arrivals; the displayed recurrence and its stationary-mean counterexample are our derivations.

Bintu2005 review was found as background but is not treated as a fresh original-method authority. Deep Equilibrium Models is already indexed at selected Methods/Eq3-11 depth; no new full-paper reading claimed. M3's positive contraction bound is derived above rather than attributed to an unread theorem.

## Cross-stream integration decision and current readiness

M1 is the strongest immediate molecular construction: it repairs an exact response-family restriction without extra latent sampling dimension or another field solve. M4/shared hierarchy supplies an orthogonal dependence repair if morphology construction needs it. M2 and M3 remain complete viable alternatives with clear incremental burdens; all four are not a recommended stack. Learning peer's direct predictive count-law score can fit M1's full random native law; RWS can also use it without enlarging importance dimension. The same native mean-risk branch remains relevant because a richer law does not automatically improve the conditional mean estimate. These are scientific construction recommendations for root integration, not final mainline selection or released real validation.

READY for constructive cross-challenge and next integration slice. Strong question: is the useful supervision in coactivation primarily its native mean interaction or its shared joint count law? M1 permits those two contributions to be separated by a matched exclusive versus combinatorial formation and a matched mean-only versus predictive-law learner, without turning the construction into a future broad experiment list.

## Continued repair: when hierarchy and combinatorial formation actually interact

A correlated tissue prior is not automatically useful merely because it produces covariance. The precise noncommuting operation is joint exposure entering the configuration product. For K=2,J=0 and an output concentrated on configuration11, write a_k=x_k/(1+x_k); response is a1*a2. Consider two latent environmental alternatives giving each a_k the same marginal values s and1-s with equal probability, where s=sigmoid(b). Independent alternatives give E[a1*a2]=1/4. A common alternative with a1=a2 gives E[a1*a2]=(s^2+(1-s)^2)/2=1/2-s(1-s). Their difference is(s-1/2)^2, although the marginal means of both channels are identical. This is an exact illustrative derivation, not an executed data/check or a Gaussian equality claim. Continuous Gaussian shared factors give the analogous covariance term E[a1*a2]=E[a1]E[a2]+Cov(a1,a2).

If two image-defined sender regions feed different channels at one receiver, a shared coarse innovation can therefore change the receiver's native mean as well as joint output covariance. Replacing shared latent states by their means or sampling the two regions independently destroys this term. This gives one coherent integration with the morphology hierarchy: shared H-conditioned innovations -> correlated sender exposures -> exact combinatorial formation -> fixed capture. The hierarchy and occupancy solve complementary restrictions; no stock history or recurrent feedback is needed to state this object. A generic correlated latent nonlinear formation model remains the closest comparator, so the argument proves a capability relative to the stated independent/exclusive reductions, not statistical superiority.

Learning peer's PGF route should include joint probes over separated native supports and gene pairs, as well as marginal probes and the native mean-risk branch. A score using only one-entry probes cannot distinguish an independent latent law from a correlated law with identical one-entry marginals. Joint probes can distinguish some such laws but finite selected probes do not identify an unrestricted scene law, and one tissue scene is not many independent environmental replicates. Group weighting and source-level generalization remain essential. This is a concrete supervision restriction, not a reason to demand unsupported molecular labels.

M1 parameter economy also needs a fair repair. Interaction J and state-specific B can trade off, so J is not a uniquely interpretable synergy coefficient. Use J=0 independent occupancy as a complete useful alternative before adding J; it already supplies the AND product through B11. Compare state-dependent J_a=sum p_s J_s only when that extra response modulation is the object under study. The default candidate can therefore be exact independent multi-site formation with a structured B, rather than claiming all pair interactions are needed. Keep the full pairwise model available and explicit, not silently regularized into a singleton table. Finite structured-B constraints and J bounds are saved model choices; no holdout-tuned configuration pruning.

## Implemented source slice — M1 only

`src/virtualst/formation_capture/cooperative.py` now defines `CooperativeFormationCapture`, a subclass of the unchanged core. Default `occupancy='independent'` enumerates all Boolean configurations, with structured positive profiles `softplus(base + q*main + pair(q)*pair_profile)+floor` followed by the global normalization. `pairwise` adds bounded state-dependent J; `exclusive` enumerates only zero/singletons and allocates neither pair profiles nor interaction parameters. Exclusive structured profiles can reproduce the original free singleton table exactly: base=old_raw_B0 and main_k=old_raw_Bk-base. This supports a meaningful exact formation control, not a deliberately smaller unrelated predictor.

The constructor takes ordinary core dimensions and kwargs plus occupancy, prior_mode, max_configurations and interaction_bound. Caps are2<=K<=8 and legal Q<=max_configurations<=256. Configuration ordering is deterministic binary-mask order (exclusive zero then channel singletons); configurations/pairs are persisted buffers. The config reconstructs this class; wrapper must save its class identity separately. External prior mode deletes the inherited prior network and rejects prior() calls; no disconnected prior parameters remain. The integrator supplies [L,A,S] joint states and differentiable [A,F] conditioned features. No feature detach occurs. Independent mode owns no J parameter; exclusive owns no pair parameter. The original core's raw profile table is removed rather than left dormant.

The implementation retains full Z,p in sender, receiver and gene profiles, and in J for pairwise mode. It reuses core field/adjoint, conductance, positivity/failure, forward gene chunks and capture primitives; the short state-to-field chain is repeated because the old private coefficient function does not expose x and would compute an unused old profile table. Neither core.py nor learner.py is edited. Exact configuration summation is differentiable log-softmax algebra. The full inherited model has positive self-field exposure; numerical x<=0 fails explicitly. The analytic zero-exposure boundary described for a future contact-only variant is not implemented or approximated by a floor.

Work counters add attempted configuration visits, configuration-pair visits, structured-profile calls/values to the inherited formation/field/capture counters. The complete S*Q*G profile table and L*A*S*Q coefficient array are materialized; gene chunks bound the atom-gene intermediate, not those arrays. Parameter economy is O(S*K^2*G), while actual profile contraction still costs O(L*A*S*Q*G). Finite K/Q caps are honest exponential-work limits, not a scalable arbitrary-K claim. Existing first-order implicit field-gradient and residual limitations remain.

Read the complete peer drafts/latest repairs. The chosen integration is external hierarchy A joint states with mean-anchored count-law learning, while source choices remain separable. No M2/M3/M4 source is added. A single targeted invented `check_cooperative.py` was authored for exact AND probabilities/derivative, full parameter-gradient connectivity, same-process configuration/state reload, and exact old-exclusive forward/state-feature-gradient reduction. It has NOT been executed; fresh-process whole-wrapper persistence belongs to the integration boundary. No scientific test, fitting, pixels or encoder execution occurred.
