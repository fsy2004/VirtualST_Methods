# Native morphology-distribution learning with joint molecular uncertainty

2026-11-08. OPEN_CONSTRUCTION; originated V048. Current ownership follows AGENTS.md and the original journal. Astra/high under latest direct user request. The full H-only native prediction/mechanism mandate, fixed72 fitting ROIs/fold,256 genes and36 evaluation ROIs remain unchanged. No new real study is released.

## Consequential repair and ancestry

The V047 conditional token-state proposal made every image token an independent random molecular state. For identical repeated image information with weights1/T, independent states induce intensity variance Var(theta_z)/T. For equiprobable rates .2 and4, the mean is2.1 for everyT but count variance is2.1+3.61/T. Thus duplicating encoder tokens changes the observation likelihood without changing evidence. This is an analytic counterexample, not a measured tissue property. The Nov8 read-only attempt to run its numerical witness failed to launch Python; it was never counted as an executed check.

Replace token random states by deterministic integration against an image-distribution dictionary. Molecular allocation occurs at the observed native-count level. This is a changed statistical law, not an exact sampler optimization of the earlier token-state model. It retains V047's positive shared molecular profiles, source-activity model averaging and exact scale moves. FormationCapture already distinguishes physical atoms and native image descriptors; encoder tokens are not measured cells or disjoint capture atoms. This remains a learned positive-factor mean class; factorization alone does not establish novelty.

## Full learning and H-only deployment

For source-only H tokens x_it, fit a full-feature standardized image dictionary with positive likelihoods ell_v(x). The current executable recipe uses source-balanced centering, within-source diagonal feature scales, farthest observed anchors and a center-distance bandwidth. It retains raw source mean differences; no query-patient centering is applied. This recipe is explicit but not yet validated on the real input seam. Constant dimensions use unit scale and contribute zero within-source variation; size requires at least two distinct anchors.

Define rho_v(x)=ell_v(x)/sum_j ell_j(x), and s_iv=sum_t w_it rho_v(x_it), where normalized w are statistical image-integration weights, not claimed molecular capture probabilities. Save the dictionary/scales/bandwidth. Exact duplication with split weight leaves s unchanged. The same invariant holds for any later predictor that consumes only s.

Learn W_vr on each row's simplex, theta_rg>0, and source activity e_dg (none/shared/gene scope). W_v ~ Dir(alpha_v); theta_rg ~ Gamma(a0_rg,b0_rg). The native law on observed entries is

    q_ir = sum_v s_iv W_vr
    mu_ig = sum_r q_ir theta_rg
    Y_ig | W,theta,e ~ Poisson(e_dg mu_ig).

Masks select both count and exposure terms. Native zeros remain in exposure. Training-only supplied proper priors are required; original empirical-prior calibration and source-unobserved genes remain explicit production choices. Scope/kappa has the earlier finite prior; no held outcomes select it.

The new-source predictor is

    E[Y_query|H_query,Y_fit] = s_query E[W theta | fitting data].

New-source e is independent and has prior mean1. No fitted source effect, query RNA, target depth or query optimization enters prediction. E[W theta] must not be replaced by E[W]E[theta]. Save the image dictionary and posterior mean response matrix; the H-only API needs no training labels, source offsets or sampler. A low-rank factor label permutation leaves the response unchanged.

## Exact two-stage count allocation

The conceptual Poisson components have rates e_dg s_iv W_vr theta_rg. Their full N-by-V-by-R-by-G allocation tensor is unnecessary:

1. For each observed positive Y_ig, draw n_irg ~ Mult(Y_ig, q_ir theta_rg / mu_ig). Accumulate n_rg and n_ir=sum_g n_irg.
2. For each positive n_ir, draw n_ivr ~ Mult(n_ir, s_iv W_vr / q_ir). Accumulate n_vr.

Conditional v probabilities do not depend on g or e. Summing independent multinomials with these shared probabilities gives exactly the required sufficient statistics. This is an exact compression, not a variational approximation. Core contractions cost O(NRG+NVR), rather than forming NVRG entries; this is algebraic work accounting, not a real runtime benchmark.

Given n and e, theta_rg has Gamma shape a0_rg+n_rg and rate b0_rg+sum_i M_ig e_dg q_ir. W_v has density

    Dir(alpha_v+n_v) exp(-sum_r C_vr W_vr),
    C = s^T [(M * e) theta^T].

With L_v=max_r C_vr, sample U_vr~Pois((L_v-C_vr)W_vr), then W_v~Dir(alpha_v+n_v+U_v). The augmented exponential becomes exp(-L_v sum_r W_vr)=exp(-L_v); discard U before other blocks. This is an invariant transition, not an independent draw from the tilted Dirichlet. Large tilt can still slow mixing.

Source scope probabilities use the exact integrated activity likelihood at current W/theta; sample activity conditionally, then profiles and scope-correct exact scale moves as in V047. Count allocations conditional on Y,W,theta are independent of e/scope, so they remain valid for this collapsed scope update. The subsequent W update retains its correct exposure. Finite-chain mixing must be assessed at the deployed response matrix, not raw factor labels.

## Actual checks and remaining scientific work

Executed source: tools/research_hub_20261016/morphology_count_v048.py. Independent checker: check_morphology_count_v048.py. Receipt: work/research_hub_20261016/morphology_count_v048/checks.json; graph scoped finish records execution. All inputs invented, zero real data reads/fits.

Independent two-profile integration gives predictive mean3.2571139753; joint sampler gives3.2517292810 (batch SE .0102708859); product of separate posterior means gives3.6870591153. Tilted-Beta exact/sample means .6886277192/.6874378576. Image-duplication error1.11e-16; exposure identity error1.42e-14; saved H-only reload error0. These check the changed operation, not VirtualST efficacy.

Next complete the strong direct same-dictionary native-risk predictor and source-activity joint-learning witnesses, then inspect the actual full-token production seam. Continue the entire indexed multidisciplinary reading mandate concurrently; these positive checks do not release a short new real card. Both research goals remain unachieved.

## Primary reading recovered during V048

- CTPF2014: primary paper generative/variational equations, Table1, initialization, results/controls and evaluation split read; whole code audit incomplete. Official src/collabtm.cc blob338690354fe50fbd6de3ae47bcfafdb181a97e2b, batch and cold-start prediction/inference paths; gpbase.hh blob63914f96ffef19842baa7808b82d9557d51ca7bf rate updates read. Cold-start count increments are skipped while matrix-wide rate updates persist in inspected batch paths. Therefore do not infer an untouched private prior from the paper's cold-start prose or reproduce that path as missing-RNA inference. This is a static path observation, not a reproduced published-result error. Paper: https://proceedings.neurips.cc/paper_files/paper/2014/file/725a9842a78cde3a681babf8e704f191-Paper.pdf ; code: https://github.com/premgopalan/collabtm/blob/master/src/collabtm.cc .
- iVAE2020: primary Sections3-4, theorem1 rank condition, theorem4 consistency assumptions, Section5 selected simulations; supplement B.2 proof steps and H.1-H.2 read. Auxiliary labels need sufficiently varied natural parameters; two patient identities alone do not supply arbitrary latent identifiability. No claim that this theorem proves the current conditional mean identifiable. Main: https://proceedings.mlr.press/v108/khemakhem20a/khemakhem20a.pdf ; supplement: https://proceedings.mlr.press/v108/khemakhem20a/khemakhem20a-supp.pdf .
- Distribution regression2016: primary setup/estimator equations7-10, error decomposition15-17, theorem5 and related interpretation read, not all40pages/proofs. Bag number and within-bag sample count address different error terms under its IID assumptions; overlapping histology tokens do not automatically meet those assumptions. https://www.jmlr.org/papers/volume17/14-510/14-510.pdf .
- NCEM/DestVI primary PMC requests returned CAPTCHA; SpotClean publisher redirect failed. Existing molecular-source ledgers retain earlier depth. These requests added no full-text reading.


## Source-learning witness and DestVI primary update

The executed invented source-shift witness used72 fitting rows from two simulated sources and101 new image mixtures. Conditional-mean MSE: joint .2406944664, no-activity4.0248026159, convex same-dictionary native-risk2.5323961063. Direct KKT residual3.47e-16. Maximum response batch SE .1632915; this is a positive constructed mechanism example with finite mixing uncertainty, not real accuracy. Exact receipt/source admission in work/research_hub_20261016/morphology_count_v048/source_witness.json and original journal.

DestVI primary XML SHA2564f4ff76c4f3f50bf449c7717252092f7e4a6881b639c2793bd0c92f70d0f8528 was acquired from https://www.ebi.ac.uk/europepmc/webservices/rest/PMC9756396/fullTextXML . Read main narrative and every Online Methods subsection; truncated hypoxia validation paragraph was separately recovered. Figure pixels, supplementary PDF/tables and full reproduction remain pending. The method transfers a single-cell decoder, models within-type continuous state, and uses target RNA/library size for spatial inference. Empirical state priors constrain technology/state confounding. Our transfer is structured shared/private variation, with a genuinely H-only new-source marginal. No target depth is imported.

Reproducibility requirements pin scvi-tools542d63e4854d08d03dc99611f629088c409c053a. Read full scvi/module/_mrdeconv.py (blob7b66a73d3252df79adda305df877f6004c475463) and scvi/model/_destvi.py (blob29d1cb9c2f652d0290db2fda0a02db1a45955388) at that revision. The inspected decoder is frozen; expression enters gamma inference and library scaling; inference is MAP. This exact revision is the reproducibility repository's dependency, not proof every later paper extension occurs in it. https://github.com/romain-lopez/DestVI-reproducibility/blob/master/requirements.txt


## Actual H seam, locality repair, and deployment

The first real H-only dictionary seam ran39.87seconds with159875072 peak private bytes, using only the already admitted bank and72 source supports/fold. Its broad-kernel source distributions had entropy3.4581-3.4612 (maximum log32=3.4657) and average component range .00343-.00459. No RNA or native predictor was read/fitted. For any nonnegative response b, mu_i/mu_j is a convex combination of s_iv/s_jv; a nearly constant positive dictionary bounds achievable expression contrast. This explains a representation restriction, not the biological cause of prior failed methods.

Read van der Maaten/Hinton2008 Section2, conditional probabilities/perplexity search (https://www.jmlr.org/papers/volume9/vandermaaten08a/vandermaaten08a.pdf). Transfer only the high-dimensional entropy calibration, not the t-SNE display map or its empirical accuracy. For each token, solve H(softmax(-beta*d))=log(P), P=sqrt(V), fixed before the new H check. dH/dbeta=-beta*Var(d)<=0. Equidistant nearest ties impose an entropy floor; retain those equal weights when the requested entropy is unattainable. Query bandwidth depends only on that query token and saved training anchors, not other query rows or RNA.

Actual H-only repair ran29.71seconds with192966656 peak private bytes. Source component ranges .08323-.11021; this restores contrast capacity, not gene relevance. Entropy equations, affine distance-scale invariance and token-duplication invariance passed. Exact receipts are h_dictionary_probe.json and locality_probe.json in the existing work directory. Locality code is locality_dictionary_v048.py.

Added saved local prediction (anchors/scales/perplexity/response only), checked in a fresh Python process with exact agreement. Its entropy/integration functions were AST-identical to the actual-H checked revision; reused that evidence. Initial reconstruction of the prior source snapshot suffered Windows LF-to-CRLF translation; the failed hash check was retained, exact original bytes restored, and the unchanged checker passed. Journal records the old source as superseded and the current saved-query reuse separately. No extra H/native fit was run for this storage repair.

Next jointly compare the repaired H representation and native inference against a strong same-information direct response, while resolving proper training-only priors/all-zero genes and posterior precision within the finite resource contract. Complete original-source coverage remains active and cannot be replaced by these witnesses.


## Source-learning consequence: proper response moments / V051

This closes a mathematical prerequisite of the current construction while full original-source learning remains open; it does not release a new model or real experiment. Formal analytic-bridge reading motivates making the expectation/interchange conditions explicit.

For finite observed integer counts, use the full Poisson probability mass L(Y|W,theta,e), including factorial constants. Every factor is in (0,1] for finite strictly positive rates. With proper positive Gamma profile/activity priors and a proper Dirichlet mapping prior, 0 < Z_Y = E_prior[L] <= 1. Thus the posterior is proper. For every nonnegative random variable A with finite prior expectation, E_post[A] <= E_prior[A]/Z_Y. This existence bound need not be numerically sharp.

Each response B_vg = sum_r W_vr theta_rg satisfies 0 <= B_vg <= sum_r theta_rg. Gamma priors have all positive integer moments; hence all response moments exist. For a saved query distribution s in the simplex, sB has finite mean and variance. A new independent source activity with prior mean1 therefore gives E[Y_qg|H_q,Y_fit] = s_q E_post[B_:g]. Tonelli applies to the nonnegative sums/integrals, and the finite-moment bound supplies integrability for response-based signed error decompositions. It does not by itself justify differentiation of the posterior or certify Monte Carlo mixing. E[W]E[theta] remains a different quantity.

The production prior cannot use a zero empirical gene mean as the Gamma mean. One complete proper-prior option to consider in the eventual joint reconstruction is m_g ~ Gamma(k0,k0/m_star), xi_rg ~ Gamma(a,a), theta_rg=m_g xi_rg, with positive fitting-only m_star,k0,a. This has positive finite moments without an arbitrary numerical floor. It is a hierarchical model change with a new m_g inference block, not silently equivalent to the current fixed prior_mean API; no implementation is claimed here.

If a gene is entirely unobserved and its prior is independent across genes and exchangeable over programs, its theta column retains the prior independently of W. Since each W row sums to1, E[B_vg|other genes]=E[m_g]=m_star for every v. No image-specific gene effect is learned without a cross-gene prior. If a gene is observed with all zeros, its likelihood includes exp(-sum_{i,r} M_ig e_dg q_ir theta_rg), so it does update the positive expression distribution; treating zeros as missing changes that law. Exact biological absence would require an explicit zero-mass component and its evidence, not replacing a numerical failure by zero.

Next consumer: substantial joint representation/learning/inference reconstruction after the remaining original learning. Resolve fitting-only hierarchical-prior estimation, source activity and response precision jointly; retain direct same-information prediction controls. This prerequisite establishes existence and the all-missing/all-zero distinction, not biological identifiability or native-risk improvement.


## Distribution-regression transfer: separate discretization from patient information

Source: Szabo et al., JMLR2016 pp1-40 plus arXiv1411.2066v4 pp41-45 read in full. Its IID bag/bag-member and bounded-response assumptions do not describe overlapping histology tokens and native Poisson counts. Keep the two error levels but establish the task-specific law rather than importing a minimax rate.

For fixed saved response B and simplex representations s,s_prime, delta=s-s_prime has zero sum. Subtracting the midpoint of the minimum/maximum B_:g gives the exact deterministic bound

    |delta B_:g| <= 0.5 (max_v B_vg - min_v B_vg) ||delta||_1.

It applies to the saved posterior response mean as well. Thus representation-integration error and response contrast jointly determine query sensitivity. More token copies leave s unchanged and give zero approximation improvement; reducing actual integration error is a different operation. This bound neither estimates gene relevance nor supplies an accuracy gain.

For random token features phi_t with a common conditional mean mu and normalized deterministic weights, the exact conditional mean-embedding MSE is sum_{t,u} w_t w_u E[<phi_t-mu,phi_u-mu> | source]. IID reduction drops off-diagonal covariances; overlapping/repeated tokens do not justify that step. A duplicated observation with split weight reproduces every covariance contribution. Patient-level variation must therefore stay a separate term in joint learning and evaluation. This derivation supplies a concrete seam for future patient-aware distribution learning, not a new experiment or completed whole reconstruction.


ITE source learning at8834f4ef1228e72d4f415568c69625de0d061a60: exact empirical embedding distances must be built from the same normalized expected-kernel Gram entries, d_ij^2=G_ii+G_jj-2G_ij. The nonlinear example instead uses sqrt(abs(Ustat)), which has nonzero self-distance for an identical two-point bag with off-diagonal kernel r<1: U=r-1, D=sqrt(1-r). Keep the exact empirical object as the direct-transfer control; source nuisance and molecular structure must provide our useful difference. Current ensemble scripts select with Y_test, so their selection operation is not inherited. Native count masks/units and patient-group fitting remain authoritative.

## Effective normalization and response-error propagation / V052

Source-learning consequence of the fully read pinned Effective, StrongPNTPrefix,
GammaFactsChiProof and ResidueCalcOnRectangles files; the following is our own
finite-count derivation, not a theorem claimed by those authors. It supplies a
missing inference contract for eventual whole-operation reconstruction.

Write Z=E_prior[L], A_vg=E_prior[L B_vg], and m_vg=A_vg/Z using the full native
Poisson pmf. For any finite approximate integrals Zhat>0 and Ahat_vg, suppose
actual integration/tail bounds give |Z-Zhat|<=epsilon_Z and
|A_vg-Ahat_vg|<=epsilon_A_vg, with Zhat>epsilon_Z. Set mhat=Ahat/Zhat. The identity

    m_vg-mhat_vg = ((A_vg-Ahat_vg)-mhat_vg*(Z-Zhat))/Z

implies

    |m_vg-mhat_vg| <= (epsilon_A_vg+|mhat_vg| epsilon_Z)/(Zhat-epsilon_Z).

For a fixed saved simplex query s, the response bound is the s-weighted sum of
these entrywise bounds. If the representation is approximated by shat, decompose
s m-shat mhat=(s-shat)mhat+s(m-mhat): add
0.5*range_v(mhat_vg)*||s-shat||_1 to that integration bound. This separates
representation approximation, normalization and response integration explicitly.

A strictly positive analytic lower bound for Z can be constructed without a
likelihood optimum. Select any positive-prior-mass source-scope component.
Restrict every profile theta_rg to a finite interval [a,b] with 0<a<b, and every
activity to [c,d] with 0<c<d (scope none has activity1). Because q_i is simplex,
all observed rates lie in [ca,db], independently of the simplex W. On this box,
each observed Poisson probability is at least the smaller endpoint value:
log p_y(lambda)=y log(lambda)-lambda-log(y!) is concave, including y=0.
Therefore Z is at least the prior probability of this box and selected scope
times the product of those endpoint minima over observed entries. This lower
bound is positive and finite, though potentially too small to be useful numerically.
For fixed independent proper priors, the box probability is available from the
Gamma CDF differences; hierarchical priors require their joint box probability.

For a truncation region K, omitted denominator mass is at most P_prior(K^c)
since 0<=L<=1. The omitted response numerator is at most
E_prior[B_vg 1_(K^c)], which can be bounded by
sqrt(E_prior[B_vg^2] P_prior(K^c)) using Cauchy-Schwarz. Finite response moments
were established above. This is why probability-mass truncation alone does not
bound an unbounded native response. Add within-K integration error to these tail
bounds before using the ratio bound. A bound specialized to actual priors and
integration is required to claim useful numerical precision; observed MCMC
batch variation does not supply epsilon_Z or epsilon_A automatically.

The derivation exposes a constructive target: choose inference and coordinates
that control the saved response directly, preserve positive normalization, and
avoid estimating unidentifiable factor labels. It does not claim an efficient
high-dimensional quadrature algorithm or a measured prediction improvement.


## Response sensitivity to positive Gamma prior rates / V052

For the current fixed-prior model, hold shapes a_rg and the likelihood fixed and
write theta_rg ~ Gamma(a_rg,b_rg), eta_rg=log b_rg. Work on a compact interval
0<b_min<=b_rg<=b_max. The prior density and its eta derivative are dominated by
a constant times theta_rg^(a_rg-1) exp(-b_min theta_rg) times a polynomial.
Other priors remain proper; L<=1, B_vg<=sum_r theta_rg and Gamma moments provide
an integrable envelope for the normalizer, response numerator and derivatives.
This proves the needed local dominated differentiation. It is stronger than
merely asserting that each posterior moment separately exists.

The prior score is S_rg=a_rg-b_rg theta_rg. Direct differentiation of A/Z gives

    d log Z / d eta_rg = a_rg-b_rg E_post[theta_rg],
    d E_post[B_vh] / d eta_rg = Cov_post(B_vh,S_rg)
                              = -b_rg Cov_post(B_vh,theta_rg).

The gene h may differ from g because W/source structure couples the joint
posterior. If a common rate b_g is tied over all programs of gene g, replace
S_rg by sum_r a_rg-b_g sum_r theta_rg. The same formula, weighted by saved query
s, gives the H-only response sensitivity. For independent new-source activity
of mean1, this already is the predictive mean sensitivity; no query RNA enters.
For one isolated directly observed Gamma-Poisson rate with count total n and
exposure E, posterior mean is (a+n)/(b+E), and the derivative is
-b(a+n)/(b+E)^2, exactly -b times its posterior variance. This analytic special
case checks the sign and rate-versus-scale convention without a new model fit.

This yields a concrete consumer for whole-operation reconstruction: report or
control how fitting-only prior calibration changes the deployed response, using
joint moments and the correct covariance. The identities do not choose a prior
or identify a biological program; reliable finite covariance estimation remains
an inference task. For empirical/hierarchical priors that change the likelihood
parameterization, derive the additional score/path terms before reusing them.


## Averaging the response changes its rank constraint / V052

The rank/inertia source chain motivates distinguishing properties of each latent
state from properties of the deployed average. Every B=W theta has rank<=R,
but E[B] need not. Exactly,

    E[B_vg] = sum_r E[W_vr] E[theta_rg] + sum_r Cov(W_vr,theta_rg).

The covariance correction is generally outside the rank-R product of means.
An exact rational witness with V=G=3,R=2 uses equal mass on two states:

    W1 = [[4/5,1/5],[1/5,4/5],[1/2,1/2]],
    theta1 = [[3,1,1],[1,3,1]],
    W2 = [[1/5,4/5],[1/2,1/2],[4/5,1/5]],
    theta2 = [[1,1,3],[1,3,1]].

Both W matrices are strictly interior row-simplex and all profiles are positive.
The determinants of B1 and B2 are zero, while det((B1+B2)/2)=27/20; the determinant
of ((W1+W2)/2)((theta1+theta2)/2) is zero. Verified with Python standard-library
Fraction arithmetic, receipt work/research_hub_20261016/hub052_response_rank_witness.json.
This is a two-state algebraic witness, not a fitted posterior or a real-data gain.

Consequences for full reconstruction: R controls each latent state's structure,
not an automatic rank cap on the saved posterior response. Inspect the joint
response and its predictive function, and retain the full positive direct-response
control alongside any factorized control. Improved performance over a product-of-
means control alone could reflect this averaging capacity. The deployed function
remains s(H) times a saved response matrix; this observation does not by itself
extend its dependence on H beyond the current dictionary representation.


## HPF transfer: choose hierarchy by the required prediction moments / V052

Primary source: Gopalan, Hofman and Blei2015, main generative law and Figure3;
full author-hosted12page version read, UAI10page version compared with every
text-difference block inspected. Exact source versions/depth are in the canonical
learning ledger. The marginal calculation below is our derivation.

Let xi~Gamma(a_prime,lambda) in shape-rate convention and theta|xi~Gamma(a,xi).
Integrating xi gives

    p(theta)=lambda^a_prime Gamma(a+a_prime)/(Gamma(a)Gamma(a_prime))
             * theta^(a-1)/(lambda+theta)^(a+a_prime), theta>0.

For p>0, conditional Gamma moments and Tonelli give

    E[theta^p]=lambda^p Gamma(a+p)/Gamma(a)
              * Gamma(a_prime-p)/Gamma(a_prime), only if p<a_prime.

The integral diverges for p>=a_prime. With the paper's a_prime=.3, the
unconditional preference mean is infinite even though E[xi] is finite.
This concerns the prior law; a fitted posterior can have different integrability
and must be analyzed with its actual likelihood. Finite means of factorized
variational Gammas do not establish moments of the exact hierarchical posterior.

For our wholly unobserved gene with an independent gene-specific such hierarchy,
its prior column remains unupdated. Since W is simplex and independent of that
column, infinite positive profile means give an infinite H-only mean for that
gene. Thus the existing finite-moment proof cannot simply be carried over when
replacing fixed Gamma rates by this hierarchy.

Two constructive options remain open for the complete model: retain small
conditional shape a for near-zero sparsity but require a_prime>2 if the task
needs first/second prior response moments; or use the earlier positive-mean
hierarchy theta_rg=m_g xi_rg with proper Gamma m_g and xi_rg, whose positive
integer moments are finite. A rate-mixture with fixed a_prime>2 supplies moments
below a_prime, not all integer moments. Select and calibrate the hierarchy from
fitting information within the full model; no new numeric floor, held-out choice
or experiment is introduced by this source-learning derivation.


## HPF source consequence: integrate the deployed response / V053

Pinned HPF operative source and runner have now been read fully (exact files and
blobs in learning_progress_v048.json). Its expected-log allocation and Gamma
shape/rate updates motivate the following estimator within our existing exact
augmentation, without adopting its unmasked recommender data law or plug-in
predictive likelihood.

At a stationary augmented state (W,n,e), define A_rg=a0_rg+n_rg and
D_rg=b0_rg+sum_i M_ig e_dg q_ir. Integrating the conditional independent Gamma
profiles gives

    Btilde_vg(W,n,e) = sum_r W_vr A_rg/D_rg.

By the tower property E[Btilde|Y]=E[W theta|Y]. This preserves W/profile
posterior dependence through the state-specific conditional rate and allocation;
it is not the product of separately averaged W and theta. For any fixed query s,
Var(E[s W theta|W,n,e,Y]|Y) <= Var(s W theta|Y) by total variance. The inequality
is for one stationary draw; it does not assert smaller Markov-chain asymptotic
variance or faster mixing. Accumulate at a consistent sampler boundary before
the conditional profile draw, or recompute the conditional parameters from the
same retained W,n,e. Pairing an old conditional mean with a subsequently updated
W generally loses this identity. Saved response batch precision must therefore
be assessed for this actual estimator if it is implemented later.

For a new source, the native count mean stays s E[W theta]. Presence probability
instead equals 1-E[exp(-lambda)], and a posterior predictive count probability is
E[exp(-lambda) lambda^y/y!]. Neither is obtained by inserting the mean into the
nonlinear probability formula. H-only mean deployment can save B alone; full
predictive probabilities require an additional retained distributional state.
This defines a concrete estimator/inference seam for full reconstruction; no
new model experiment or empirical improvement is asserted.

## Archetypal source consequence: weighted finite support / V053

Cutler and Breiman (1994), all10pages, equations/proofs, Figures1-14 and Tables1-2
read including rendered pages. Archetypes are convex combinations of observed
vectors, while observations are approximated by simplex mixtures of archetypes.
The paper proves a convex inner problem and conditional uniqueness of archetype
vectors when the coefficient matrix has full column rank; its outer alternation
has no general global-optimum guarantee. Repeated starts reported by the authors
are empirical evidence about their examples. Original FORTRAN/S-Plus source is
mentioned as available from the author; it has not yet been acquired.

Our transfer is a weighted extension retaining the existing normalized image
integration measure. For source-balanced weights omega_i, minimize
sum_i omega_i ||x_i-sum_r a_ir z_r||^2 with simplex a_i and z_r=sum_j beta_rj x_j,
beta_r simplex. With a fixed, the exact coordinate target for z_r is

    c_r = sum_i omega_i a_ir^2,
    u_r = [sum_i omega_i a_ir (x_i-sum_(l!=r) a_il z_l)] / c_r.

When c_r>0, replace z_r by its Euclidean projection of u_r onto conv{x_j}; the
coordinate objective is c_r ||z_r-u_r||^2 plus a constant. This formula avoids
dividing individual residuals by a_ir when those coefficients are zero. When
c_r=0 the coordinate is unused in this fixed-a objective; any feasible z_r has
the same value, and a subsequent reconstruction-residual initialization can be
considered within the later finite optimizer contract. Splitting a duplicated
image token's weight preserves the objective, convex hull and coordinate target.
Unweighted token multiplicity would change the fitting measure. This is a
candidate deterministic dictionary operation, not a learned molecular cell-type
interpretation; source nuisance and native response learning still need the
whole-operation reconstruction and a matched direct predictor.


## Curvature-controlled recursive dictionary selection / V053

Gillis-Vavasis separable NMF was read in the31page author manuscript and17page
published version, with all figures/tables and key equations checked visually;
linked FastSepNMF.m was read in full. The published proof improves accumulated
projection error from k*epsilon_bar to sqrt(k)*epsilon_bar, changing the rank
factor in the sufficient noise condition. Use the published condition when its
assumptions hold. The author code uses squared-residual norm downdates, explicit
orthogonalization of each selected vector, relative squared residual stopping
at1e-9 and1e-6 relative near-tie handling. Its optional column-sum normalization
requires the relevant nonnegative/nonzero-column contract; do not apply it to
arbitrary signed image features. These are source mechanisms, not H validation.

Two local source corrections inform a constructive smooth score. Lemma8 states
h(y)=y^2/(alpha+|y|), mu=2alpha^2/(alpha+K)^3 and L=2/alpha. Therefore L/mu is
(1+K/alpha)^3, giving8 for alpha=K; both versions' following prose says2.
For f_p(x)=||x||_p^2, restrict to x=(1,t). Its transverse derivative is
2 sign(t)|t|^(p-1)(1+|t|^p)^(2/p-1). For1<p<2 its gradient difference divided
by |t| diverges near0; for p>2 its symmetric second difference divided by t^2
tends to0. Thus the stated simultaneous Lipschitz-gradient/strong-convexity
condition on every bounded set containing this axis is not inherited for p!=2.
The p=2 algorithm and the main theorem under its stated assumptions remain useful.

A smooth alternative retaining reduced emphasis on large coordinates is

    f_(delta,eta)(x) = sum_j [sqrt(x_j^2+delta^2)-delta] + eta/2 ||x||_2^2,
    delta>0, eta>0.

Its diagonal Hessian entries are delta^2/(x_j^2+delta^2)^(3/2)+eta. Globally it
has strong convexity at least eta and Lipschitz gradient at most1/delta+eta,
with unique minimum0 and f(0)=0. On a ball of radiusK the lower bound improves
to delta^2/(K^2+delta^2)^(3/2)+eta. This supplies an explicit admissible score
for the original recursive proof, while changing which image extremes are
selected. It needs per-step score evaluation; squared-norm downdates alone no
longer implement it. Source-balanced scaling and parameters must be learned or
fixed inside fitting information. This is an open dictionary option for the
whole reconstruction, not a claim of better tissue representation or count MSE.


## Measure-equivariant contextual image operation / V053

Deep Sets1703.06114v3, all29pages and rendered figures/tables, provides explicit
invariant pooling, equivariant layers and conditional set processing. Its
fixed-cardinality representation results do not themselves prove correctness
for a weighted empirical image distribution. Define that object directly:
nu=sum_t w_t delta_(x_t), w_t>=0, sum_t w_t=1. Starting with a fixed saved
feature map z_0(x), form

    m_l(nu)=integral z_l(x;nu) dnu(x),
    z_(l+1)(x;nu)=sigma_l(A_l z_l(x;nu)+C_l m_l(nu)+b_l),
    s_v(nu)=integral softmax_v(D z_L(x;nu)+a) dnu(x).

Induction shows that every m_l, z_l and final simplex s depends only on nu:
reordering points or splitting any weight among identical copies changes none
of them. Unlike the independent-token dictionary, a token's molecular-program
assignment can now depend on the rest of the image distribution through m_l.
This supplies a complete deterministic contextual representation option; source
or query RNA is absent. Mean-only/max-only and noncontextual alternatives serve
as distinct controls because they preserve different distributional information.

There are two coherent deployment constructions to resolve after full learning.
If this image operation is learned using fitting H alone and then fixed, the
current joint molecular learner retains deployment s(nu) E[W theta]. If its
parameters psi are jointly uncertain with molecular parameters, the response is
E[s_psi(nu) W theta], which generally cannot be saved as a single mean response
matrix. A finite retained ensemble of (psi,W theta) defines saved-only H inference;
its averaging error/cost must be included. Replacing it by E[s_psi] E[W theta]
would discard the dependence we already demonstrated matters. This is a concrete
whole-operation choice, not a release for model experiments.

For the fixed-size scalar source theorem, retain Newton's exact recurrence
k e_k=sum_(j=1..k)(-1)^(j-1)e_(k-j) p_j, e_0=1; it repairs the printed determinant
formula for orders>=3. Equality of power sums then identifies the root multiset.
On the sorted compact domain, a continuous injective map into Euclidean space
has a continuous inverse on its image. This establishes the intended embedding
argument without importing an incorrect displayed coefficient formula. It gives
no finite-dictionary identifiability claim for the current weighted image law.


## Contextual distribution stability / V053

Wagstaff2019 main8/supplement6pages and2022JMLR56pages, including full proofs,
were read as one extended lineage. The2022 result distinguishes exact max
representation from its one-dimensional log-sum-exp approximation, and constructs
an alternating sorted-coordinate target whose low-dimensional sum-decomposition
has worst-case error at least half its range. This is a statement about universal
function classes, not a lower bound on this task's patient MSE. It supports making
our restricted target and information-preserving interactions explicit rather
than increasing width solely to meet an unrelated universality condition.

For the contextual measure map above, a task-specific stability result follows
without a universal approximation claim. Fix its saved parameters and let z_0 be
L_0-Lipschitz on the image feature domain. Suppose sigma_l is c_l-Lipschitz. Let
W1(nu,nu_prime) be the Wasserstein-1 distance for Euclidean feature cost, with
finite first moments. Define L_l as a uniform Lipschitz constant in x and T_l
as the constant for changing the measure at fixed x. Initially T_0=0. Coupling
the two measures and adding/subtracting z_l(x_prime;nu) gives

    ||m_l(nu)-m_l(nu_prime)|| <= (L_l+T_l) W1(nu,nu_prime).

The contextual layer therefore admits the recursion

    L_(l+1) = c_l ||A_l|| L_l,
    T_(l+1) = c_l [||A_l|| T_l + ||C_l|| (L_l+T_l)].

All matrix norms are spectral and vector norms Euclidean. The softmax Jacobian
has spectral norm at most1/2, so its integrated simplex response satisfies

    ||s(nu)-s(nu_prime)|| <= 0.5 ||D|| (L_L+T_L) W1(nu,nu_prime).

For a fixed saved molecular response column B_:g, subtract any constant a_g
because both simplex vectors sum to1. Multiplying the preceding bound by
||B_:g-a_g*1|| yields a bound on native mean prediction change. The mean of
B_:g minimizes this Euclidean factor. For a finite joint posterior ensemble,
apply this bound state by state and average the bounds; no factorization of
representation and molecular uncertainty is needed. Exact duplicate-weight
splitting gives the same measure and hence zero change. This provides explicit
representation/context/response sensitivity, not an estimate of actual patient
shift or a performance gain. Learning the contextual map and selecting its
finite fitting operation remain part of the substantial reconstruction.


## Joint-response integration with explicit normalization error / V054

Full reading of AssemblyQ, FullLineChi, FullLineChiAssembly, FullLineChiProof,
SeamL and TracesChi at formal-math commit16a5ce41304fcdaea4e0be7c132e1c361dc26da5
provides a transferable construction practice: establish the domain and common
majorant, discharge the concrete identities, retain separate approximation terms,
and establish denominator positivity before assembling a ratio. The following
is our elementary response derivation, not a theorem about VirtualST from that
number-theory source and not a replacement for the unfinished whole mechanism.

Consider a finite saved joint-state collection indexed by j, with nonnegative
unnormalized weights u_j and Z=sum_j u_j>0. State j contains its own contextual
map s_j and molecular response B_j; define f_j(nu)=s_j(nu) B_j. The target for
this collection is F_g(nu)=sum_j u_j f_jg(nu)/Z. Keeping each pair together
preserves the representation/molecular dependence. The following bounds compare
finite calculations of this target; posterior approximation needs its own bound.

Let approximate weights v_j>=0 have V=sum_j v_j, and assume
sum_j |v_j-u_j|<=epsilon<Z. Then V>=Z-epsilon>0. For any common scalar center c_g,
write N_g=sum_j u_j(f_jg-c_g). If |f_jg-c_g|<=M_g over all retained states and
queries under consideration, then |N_g|<=Z M_g and the centered numerator
perturbation is <=epsilon M_g. Direct ratio subtraction yields

    |sum_j v_j f_jg/V - F_g| <= 2 M_g epsilon/(Z-epsilon).

For a verified range [a_g,b_g] of every state response, choose c_g=(a_g+b_g)/2,
giving (b_g-a_g) epsilon/(Z-epsilon). A common multiplicative weight rescaling
cancels exactly; the bound describes general absolute perturbations and is not
an assertion that such rescaling changes the predictor. For softmax contextual
responses, the range of the entries of all B_j[:,g] supplies a query-uniform
finite-state range because s_j is simplex. This range must include every saved
state, not just the averaged response matrix.

If each state is instead evaluated on a deterministic image coreset nu_tilde,
with W1(nu,nu_tilde)<=delta and per-state response Lipschitz constant K_jg from
the preceding section, and its numerical response error is bounded by eta_jg,
then, with the approximate nonnegative weights actually used at deployment,

    |Fhat_g(nu_tilde)-F_g(nu)|
      <= sum_j (v_j/V) (K_jg*delta+eta_jg)
         + (b_g-a_g) epsilon/(Z-epsilon).

Thus the finite saved-query operation can separately allocate image integration,
state response arithmetic and weight-normalization error, retaining their native
count units. Equal-weight saved states have epsilon=0 when equal weights are
represented exactly. The missing error between the finite collection and the
intended joint posterior is additional; autocorrelated samples do not inherit an
independent-sampling confidence bound. Unbounded posterior molecular responses
also do not inherit the finite saved-state range. The next integrated learner
must specify which posterior target and finite estimator it actually computes.


## Finite image-window modification and joint response / V054 / 2026-11-11

The pinned ThmD/Window.lean construction first controls the L1 change introduced
by its two ramps and then transfers that change to autocorrelation and moments.
Our corresponding finite-image calculation uses probability mass, preserving
image weights and the contextual operation already defined above. It is a
sensitivity calculation for a proposed operation, not a measured improvement.

Let nu=(1-alpha)*mu+alpha*rho, where mu is the normalized retained image measure,
rho is the normalized discarded measure and 0<=alpha<1 is discarded statistical
weight. If the union of their supports has Euclidean feature diameter D, couple
the retained mass identically and transport the remaining alpha mass from rho
to mu. This gives W1(nu,mu)<=alpha*D. For saved joint states with normalized
nonnegative weights p_j and response Lipschitz constants K_jg as derived above,

    |sum_j p_j f_jg(nu)-sum_j p_j f_jg(mu)|
       <= alpha*D*sum_j p_j K_jg.

Every context layer must be recomputed on mu; evaluating its old context on
retained tokens is a different operation. D is the feature-space diameter of
this comparison, not a physical capture length, and alpha is removed weight,
not token count. Splitting identical weighted tokens preserves both measures.
At alpha=0 the measures are identical and the response change is exactly zero.
This bound requires no target RNA, but does require finite Lipschitz constants
for the saved feature/context map; it does not bound encoder changes.

For a bounded pair statistic Q(nu)=integral k(x,y)dnu(x)dnu(y), with a<=k<=b,
the product-law expansion is exact:

    Q(nu)=(1-alpha)^2 Q(mu)
          +alpha*(1-alpha)*[Q(mu,rho)+Q(rho,mu)]+alpha^2 Q(rho).

Hence |Q(nu)-Q(mu)|<=alpha*(2-alpha)*(b-a). This explicitly retains interactions
between kept and discarded tissue. It supplies a bound for a fixed pair kernel;
a context-dependent kernel must additionally account for its changed context.
These finite bounds connect image integration choices to native-response error
and pair-interaction error. They do not select a cropping rule, release a model
experiment, or imply that the current representation captures useful biology.


## Finite native-risk learning with optimization error / V054 / 2026-11-11

The previously unread pp29-82 of Reinhardt-Wang-Zech, JMLR27(102), were read,
with equation pixels checked on pp31/46/48/51. Their Hilbert regression analysis
separates approximation, empirical-process complexity and random-design error.
Its white-noise/sub-Gaussian assumptions and ideal ERM are not automatically the
native-count experiment. We retain the decomposition and derive the finite-count
version directly, to connect the learning operation to its actual optimizer.

For observed fitting entries i (including observed zeros), let omega_i>=0 be
fixed fitting weights summing to1, mu_i the conditional native-count mean and
Y_i=mu_i+epsilon_i. Write ||h||_omega^2=sum_i omega_i*h_i^2. For any feasible
comparator f_star, an actual fitted output f_hat satisfying

    sum_i omega_i*(Y_i-f_hat_i)^2
       <= sum_i omega_i*(Y_i-f_star_i)^2 + eta

obeys the exact basic inequality

    ||f_hat-mu||_omega^2 <= ||f_star-mu||_omega^2
          +2*sum_i omega_i*epsilon_i*(f_hat_i-f_star_i)+eta.

This follows by expanding both squares and cancelling sum omega_i*epsilon_i^2.
Eta is an objective comparison gap for this loss; a gradient norm, an elapsed
budget or a sampler's acceptance count is not eta. A variational/likelihood
optimizer needs an additional bridge to this native-risk comparison. This makes
the missing bridge an explicit part of whole-operation construction.

Conditional on fixed rates and weights chosen independently of these counts, if
Y_i are independent Poisson(mu_i), then for a
fixed deterministic contrast h define X_h=sum_i omega_i*h_i*(Y_i-mu_i),
v_h=sum_i mu_i*(omega_i*h_i)^2 and b_h=max_i |omega_i*h_i|. Its exact log MGF is

    log E exp(t X_h) = sum_i mu_i*(exp(t*omega_i*h_i)-1-t*omega_i*h_i).

Using exp(u)-1-u <= u^2/[2*(1-|u|/3)] for |u|<3 gives
log E exp(t X_h) <= t^2*v_h/[2*(1-|t|*b_h/3)]. Thus for z>0,

    P(|X_h| > sqrt(2*v_h*z)+(b_h/3)*z) <= 2*exp(-z).

For a fixed finite contrast class of size M, a union bound with
z=log(2*M/delta) controls every member simultaneously. This permits selection
within that prespecified class; a fitted continuous class requires its own
covering/chaining argument. A fixed-contrast bound cannot be substituted at a
response chosen using the same counts without that step. The rates mu_i are
unknown, so this is not an already computable error certificate. Shared latent
source activity can induce marginal dependence; the stated calculation is
conditional on rates and requires a separate treatment of that mixing. Patient
sampling/generalization is also separate from conditional count fluctuations.

Useful construction consequence: choose a finite learning objective and saved
H-only response first, then derive its approximation, count fluctuation and
optimization terms in the same units. Patient/source weighting is fixed inside
fitting; neither a larger spot count nor the source's IID-function sample size
can substitute for independent patients. This does not reopen any frozen run.

### Source formula repairs retained for transfer

On p31, the proof's claim N(H,d,tau)>=2 for tau<=U/2 does not follow for an
arbitrary class: a singleton nonzero function has U>0 and entropy0. Anchor the
class at zero or retain a separate U/sqrt(n) term in the chaining bound. Theorem5
already has localized finite-entropy assumptions; this observation concerns the
written proof step, not a claim that every downstream theorem is false.

On p46, with K=floor(log2(alpha)), the printed residual2^(-K+1)*alpha is not<1.
A concrete corrected scalar construction uses K=ceil(log2(alpha)), exactly K
doublings and final multiplier alpha*2^(-K) in(1/2,1] for alpha>1; handle sign
separately. On p51, the signed-polynomial scale needs max(1,max_i |a_i|), as in
the adjacent ReLU statement, to bound every normalized coefficient in Horner's
construction. A large negative constant is a direct counterexample to using
max_i a_i alone.

On p48, D_l=2^l*D^(2^l) does not satisfy the displayed identity2*D_l^2=D_(l+1).
A simultaneous range/error induction repairs that step without using the false
identity: let e_l=max_j |y_j^l-z_j^l|, exact products |z_j^l|<=D^(2^l), and
local multiplication errors |r_lj|<=delta_prime. Then

    e_(l+1) <= 2*D^(2^l)*e_l + e_l^2 + delta_prime.

For delta_prime=delta/(Ntilde^2*D^(2*Ntilde)), D>=1 and0<delta<1/2,
e_l<=4^l*D^(2^(l+1))*delta_prime<=delta<1 for l<=log2(Ntilde).
The recurrence proves this bound inductively; e_l<=1 bounds its square term.
At l=0 the inputs satisfy D_0=D exactly; at l>=1, |y_j^l|<=D^(2^l)+1
<=2*D^(2^l)<=D_l, which justifies every local multiplier's input range. These
are analytical repairs of the displayed construction, not a new implementation
or certification of all complexity claims in that paper.


## V054 CountsDiff transfer: joint posterior bridge and mean endpoint / 2026-11-11

Source: CountsDiff, published PMLR306:114123-114161 (39 pages), pinned author
code8978cea09702419ed1fe2dd474d510c2b00618d4. Exact reading and source bytes are
in learning_progress_v048.json. The following is our analytical transfer;
no new model experiment or empirical gain is claimed.

Let K=x0-xt be the nonnegative missing-count vector conditional on xt and lawful
conditioning H. With fixed attrition sigma and beta_g=(p_s-(1-sigma_g)p_t)/(1-p_t),
the fixed-x0 bridge samples B_g|K ~ Binomial(K_g,beta_g) and deaths from observed
xt. Integrating the joint posterior gives

    E[B_g | xt,H] = beta_g m_g,
    Var(B_g | xt,H) = beta_g(1-beta_g)m_g + beta_g^2 Var(K_g | xt,H),
    Cov(B_g,B_h | xt,H) = beta_g beta_h Cov(K_g,K_h | xt,H), g != h.

The covariance expression assumes conditionally independent binomial thinning
across genes. Replacing K_g by independent stochastic rounding of m_g retains
its expectation but replaces its variance by frac(m_g)(1-frac(m_g)) and removes
joint covariance. If K is0or2 equiprobably, xt=0 and beta=1, the exact terminal
law is0or2 while rounded mean gives1 deterministically. This is a finite-step
posterior plug-in discrepancy; exact infinitesimal reverse rates can depend only
on the conditional mean and are not refuted by this example.

A constructive replacement is to draw a shared molecular/program state and its
joint K posterior before thinning. For the current molecular mixture, preserve
shared W and theta inside the response average E[W theta], including state-induced
gene covariance, then apply the count bridge conditionally. Sampling K independently
from its marginal means is a different operation. For squared-error deployment,
use the integrated conditional response as the point estimate; posterior draws
serve distributional endpoints. A full fitted joint posterior and native-risk
learning rule remain to be integrated after the requested original learning.

The weighted Poisson denoising objective w(t)*(a-y log(a)) has conditional optimum
E[y|xt,t,H] for positive time-only w and unrestricted positive a (boundary optimum0
when the conditional mean is0). This supplies an explicit moment-learning route,
but the paper's B.5 weight identity alone does not establish process-likelihood
equivalence: q=1-exp(p(1)-p) changes endpoints and the corrupted-state law.
A valid time reparameterization transforms the schedule, state distribution and
model time together. Preserve that distinction in any count-bridge objective.

The original imputation loop accesses observed target RNA. Our deployment must
instead integrate from H and learned fitting-only state. RNA-derived cell types,
observed target counts and transductive preprocessing are not free conditions for
the H-only operator. Strong comparisons should separate joint posterior sampling,
its Rao-Blackwell mean, direct native-risk prediction, and the same-information
conditional-mean denoising transfer. Their actual fitting remains open.


## V055 source-aligned weighted moments and joint-state endpoint / 2026-11-11

CountsDiff trainer, preprocessing, masks, metrics and generator are now fully read
at the pinned commit (17/81 acquired files total, including subsequent saved-evaluation/EMA reads). Exact hashes and source-level
observations are in learning_progress_v048.json. No author code was executed.

Let C=(H,x_t,t,observed-mask) and K=Y-x_t. A weighted Poisson moment objective
E[A_g*(a_g(C)-K_g log a_g(C))] has unrestricted optimum

    a_g*(C) = E[A_g K_g | C] / E[A_g | C],

whenever the denominator is positive; zero numerator gives the boundary optimum.
Thus time-only positive weights cancel conditionally, but outcome-dependent masks
or per-cell valid-count normalization need not cancel unless conditioned upon or
conditionally independent of K. The author's zero-derived mask changes the learned
population: if Y is0or2 equiprobably and only positive Y is marked valid, at a
fully thinned state a=2 minimizes that masked objective, whereas E[Y]=1 minimizes
native MSE including observed zeros. This analytical example isolates selection,
not an empirical attribution of the paper's reported outcomes.

For our operation, partition original patients before learned preprocessing;
retain native observed zeros and distinguish assay unmeasured entries. Use fixed
within-patient weights and equal patient weights matching the declared endpoint.
A finite H-only mean risk is

    R(mu) = (1/P) sum_p sum_(r,g) omega_prg (Y_prg-mu_prg(H_p))^2,
    sum_(r,g) omega_prg = 1 for each fitting patient p.

Any nuisance fitting, representation or molecular state uses only fitting data.
Evaluation preserves its frozen weighting and masks. The actual measurement mask
can define the observed-target estimand; recovering truly unmeasured expression
requires additional assumptions, not a relabeling of zero as missing.

For shared state Z=(W,theta,activity), retain a joint H-conditioned law q_phi(Z|H)
and native observation mean lambda_g(Z,H). The point operation is

    mu_g(H) = integral lambda_g(Z,H) q_phi(dZ|H),

with shared-state integration. Under conditionally independent Poisson observations,
Cov(Y_g,Y_h|H)=Cov_q(lambda_g,lambda_h) for g!=h and
Var(Y_g|H)=E_q[lambda_g]+Var_q(lambda_g). A posterior sampler supplies this joint
structure; the deterministic/integrated response supplies the MSE endpoint.
For independent approximate posterior draws with mean mu_q and covariance Sigma_q,
independent of the held target conditional on H and fitted parameters,

    E[||Y-average_(m=1..M) Ydraw_m||^2 | H]
      = tr Var(Y|H) + ||E[Y|H]-mu_q||^2 + tr(Sigma_q)/M.

Integrating each observation draw to lambda removes E_q[diag(lambda)]/M from the
Monte Carlo contribution; integrating state too removes the remaining state term.
For correlated draws replace Sigma_q/M by the covariance of their average. This
makes the gain mechanism precise: preserved joint state can improve learned
conditional means, while extra sampling noise cannot improve expected MSE at a
fixed fitted law. Finite quadrature bias and learning error still require control.

Construct the fitting operation around this mean and joint observation law;
compare its integrated mean against direct native-risk learning and a matched
H-conditioned moment-denoising transfer. CountsDiff's RNA imputation, validation
labels and scVI evaluation representation are not deployment inputs to this H-only
operation. The learning algorithm and whole-source synthesis remain open; no new
model experiment is released by these derivations.


### V055 categorical-state integration and observation scale / 2026-11-12

The pinned HI-VAE comparison uses a most-probable categorical state and latent
mean at inference. A source-inspired repair for our H-only molecular operation
is a finite mixture sum over state s and integration within state:

    mu_g(H) = sum_s pi_s(H) integral lambda_g(z,s,H) q(dz|s,H).

Keep state probabilities in the saved H-only operator. For a two-state example
with probabilities(.6,.4) and native means(0,10), the integrated point is4 while
the modal-state point is0; conditional squared-risk excess is16. For softplus
decoding, substituting a Gaussian latent mean also differs from integrating the
convex decoder. This is an analytical comparison of inference operations, not
a measured gain or an independent reproduction of the HI-VAE paper. The useful
next design is finite state summation with shared within-state molecular response
integration, fitted with patient-weighted native-risk and a compatible joint law.

Preserve native observation scale throughout fitting and query: masked RNA may
not enter a normalization denominator before masking, and an inverse transform
must match its forward map. Under H-only deployment any exposure/scale entering
the operator must be observable from lawful H/geometry or learned and integrated
from fitting information, not recovered from held RNA totals. This joins the
state-integration design to the actual capture observation contract.


### V055 finite-step state-preserving categorical/count bridge

The ReMDM baseline in the pinned CountsDiff repository fills every masked target
before remasking. For a fixed clean category C, let alpha_t be the probability
that the current token is visible. Suppose a visible token is remasked with
probability sigma, and a masked token is revealed with probability rho. Matching
the desired visible marginal alpha_s requires

    alpha_s = alpha_t*(1-sigma) + (1-alpha_t)*rho,
    rho = (alpha_s-(1-sigma)*alpha_t)/(1-alpha_t).

For alpha_t<1 and increasing visibility alpha_s>=alpha_t, admissibility requires
0<=sigma<=min(1,(1-alpha_s)/alpha_t), with the alpha_t=0 case rho=alpha_s.
At a fully visible endpoint handle the deterministic endpoint directly. Filling
all masks and remasking everything independently gives visibility1-sigma, so
it matches the requested next level only when sigma=1-alpha_s. This is an exact
one-step marginal calculation; it does not measure the baseline's empirical loss.

A constructive shared-state bridge samples latent molecular state Z conditional
on H and the current corrupted state, then samples clean categories/counts jointly
conditional on Z and the observation. Apply the above categorical bridge or the
previous binomial count bridge conditional on that clean state. Marginalizing
this joint posterior preserves dependencies and the intended finite-step law
when the assumed forward model and posterior are exact. Approximate posterior
learning creates a separate error term. For multiple coordinates, using independent
marginal category predictions generally discards shared-state covariance.

This offers two coupled operations: a posterior bridge for coherent stochastic
molecular profiles, and joint-state integration for the native-MSE point output.
The learning problem must identify shared state using fitting-only information;
H-only deployment marginalizes that state without test RNA or RNA-derived labels.
Next integrate this transition with the existing positive-profile/state dictionary
and patient-weighted native-risk objective after the remaining original learning.


### V055 native moment and measure-weighted attention repairs

With retained exposure L fixed by lawful conditioning C and c>0, squared error
on U=log(1+cY/L) estimates E[U|C]. Inverting that mean yields
(L/c)*(exp(E[U|C])-1), whereas native squared error requires
(L/c)*(E[exp(U)|C]-1). Jensen gives a downward gap unless U is conditionally
constant. With L=c=1 and Y equiprobably0or2, the inverse-log mean is sqrt(3)-1
while the native mean is1. A useful correction is to learn the native conditional
moment directly or integrate exp(U) under the fitted joint state, including
exposure if it is latent. A variance-only lognormal correction is exact only
under the corresponding conditional Gaussian assumption.

For positive random-feature attention, zeroing an absent raw key does not remove
it because phi(0)>0. Use measure weights a_i directly after feature mapping:

    response(q) = phi(q)^T sum_i a_i phi(k_i) v_i
                  / (phi(q)^T sum_i a_i phi(k_i)).

Absent/padded atoms have a_i=0; splitting one atom into identical copies with
weights summing to its old weight preserves numerator and denominator exactly.
This aligns the computational context operation with the tissue measure already
constructed in this document. Conditions on a positive denominator and finite
feature approximation remain part of the actual operator contract. These are
analytical repairs and design inputs; the complete learning integration remains
open pending the requested full original-source learning.


## V055 ERA transfer: whole-operation context and valid summation / 2026-11-12

Pinned ERA source012c2d3957a3a6a249af2bbeeae53bbbd2182558, study173409392
node775 uses a shared per-neuron response fed by local temporal convolution,
summary/delta features, a dense global state and neuron-ID embeddings. Its global
Dense acts on a fixed neuron axis, so transfer to variable tissue support requires
a changed operator: weighted contextual H measure integration and shared molecular
state, with identity learned from observable morphology rather than held-patient
IDs. Local and global evidence enter the same native response; an arbitrary tile
ordering must not act as neuron identity. Preserve original fixed-neuron task
and MAE endpoint as source context, not evidence for our native-MSE operation.

The numerical integration study178143400 node1014 supplies a concrete repair
obligation. Its Euler loop starts from segment integrals a_n and repeatedly
replaces neighboring terms by their average, then returns the first final term.
For exact a_n=(-r)^n,0<r<1, that diagonal equals((1-r)/2)^m after mlevels and
tends to0, while sum_n a_n=1/(1+r)>0. The discrepancy exists even with exact
segment integration; apparent diagonal convergence does not estimate sum error.
It is a counterexample to this extracted fallback operation, not a reproduction
of the full benchmark or proof of which branch supplied its reported successes.

For an alternating series sum_n(-1)^n b_n, the valid Euler transformation uses
Delta b_n=b_n-b_(n+1) and sums Delta^k b_0/2^(k+1), under conditions justifying
the transformation. For b_n=r^n this is a geometric series with ratio(1-r)/2;
Kterms leave exact remainder((1-r)/2)^K/(1+r). General convergence and tail
error need their own assumptions; geometric interval growth alone does not
guarantee alternating or monotone segment terms. Alternatively accelerate the
sequence of partial sums with a justified sequence transformation. Deterministic
segment error bounds combine by a sum of absolute bounds, not root-sum-squares
unless a separate probabilistic independence model is supplied.

For our positive posterior numerator/normalizer integrals, use a quadrature
matched to that positive measure and propagate numerator/denominator errors
through the existing ratio-response bounds. Do not import an oscillatory-series
heuristic into positive latent-state integration. ERA contributes the practice
of substantive operator replacement and retention of prior branches; exact
mathematical contracts determine which operation is useful to our problem.


## V056 constrained positive-state refinement from exact moment restoration / 2026-11-12

Source operation: Navier-Stokes Appendix B/C, fully read through p166, restores
finite moments after a structural change using an invertible local moment map,
with perturbation size selected after its conditioning and positivity margins.
The following finite mixture construction is our transfer, not a PDE theorem
applied to biological counts or a completed new model.

For a fixed lawful H and finite molecular states z_j, let q_j>0, sum q_j=1,
and native intensities lambda_j(H)>=0. A richer proposed state law q_tilde can
be corrected while preserving explicitly selected moments. Form the constraint
matrix A with first row1 and additional rows a_k(z_j,H), and desired vector b.
With fixed positive diagonal D and A of full row rank, the minimum D^{-1}-norm
correction to the proposal is exactly

    delta = D A^T (A D A^T)^{-1} (b - A q_tilde),
    q_new = q_tilde + delta,   A q_new = b.

This identity follows by Lagrange multipliers for
min_delta .5 delta^T D^{-1} delta subject to A delta=b-A q_tilde.
If ||delta||_infinity < min_j q_tilde_j, positivity is retained and normalization
is exact. The conditioning of A D A^T and the minimum proposed mass therefore
determine an admissible discrepancy; small raw residual alone is insufficient.
Dependent moment rows must be removed by their actual rank, not silently inverted.
For a larger discrepancy, a nonnegative constrained projection or successive
small proposals is a different finite operation requiring its own solver.

This supplies a precise refinement interface for shared-state integration:
propose richer conditional state support/weights; restore designated physical
or fitted moments; then recompute the entire native response and objective.
If A includes every lambda_g row, q_new has the same native point prediction,
so refinement changes covariance/higher structure but cannot itself improve
squared-error point predictions. To obtain a prediction gain, the joint learning
operation must change H-conditioned means through useful state sharing or
representation, while preserving only constraints justified by the task. No
unobserved target RNA total can be supplied as b during H-only deployment.
A deployment b must be determined by lawful H/geometry and saved fitting state.

The source's derivative-changing oscillation has no automatic capture-resolution
benefit here: a finite observed H measure may not resolve that oscillation.
The transferable constructive operation is controlled joint refinement followed
by exact finite constraint restoration and complete response recomputation.
Its practical use and conditioning remain part of full-source reconstruction;
no new real experiment or empirical increment is claimed.


## V056 exact joint native-risk step with retained cross terms / 2026-11-12

Source learning from the literal four-stage recurrence and physical-prefix
identities motivates evaluating the complete changed response at each update.
The following is a finite learning construction for our positive shared-state
response. It addresses a concrete missing optimizer bridge, without asserting
that it solves the earlier real05/06 fits or improves held-patient predictions.

For a fixed fitting-only image dictionary S, a row-simplex W, positive profile
Theta, and feasible directions U,V with U1=0, put

    mu(t) = S (W+tU)(Theta+tV) = mu0 + t A + t^2 B,
    A = S(U Theta + W V),   B = S U V.

With fixed patient/observed-entry weights omega and e=Y-mu0, the exact native
squared risk on a feasible segment 0<=t<=tau is

    R(t) = R0 - 2t<e,A>_omega
           + t^2(||A||_omega^2 - 2<e,B>_omega)
           + 2t^3<A,B>_omega + t^4||B||_omega^2.

Thus an exact line minimizer lies at an endpoint or a real root of the cubic
R'(t) in that interval. Recompute R using the complete updated response before
acceptance. The quadratic term B cannot be discarded merely because each block
update is linear separately. The feasible upper bound is determined by negative
direction entries: W_ij/(-U_ij) and Theta_jg/(-V_jg), together with a chosen
finite maximum step. Retaining strict positive profiles uses a fraction below
the first boundary crossing. This is linewise finite minimization, not a global
nonconvex optimizer theorem or a claim that a numerical root solver is exact.

The same construction retains finite shared-state integration. For fixed
positive weights pi_m, sum pi_m=1, and state pairs (W_m,Theta_m), average the
A_m and B_m before forming R; never average separate W and Theta factors.
If the state weights also follow pi_m(t)=pi_m+t d_m, sum d_m=0, then

    mu(t) = mu0 + t A1 + t^2 A2 + t^3 A3,
    A1 = S sum_m [pi_m(U_m Theta_m+W_m V_m)+d_m W_m Theta_m],
    A2 = S sum_m [pi_m U_m V_m+d_m(U_m Theta_m+W_m V_m)],
    A3 = S sum_m d_m U_m V_m.

The exact risk is a degree-six polynomial; coefficients are finite weighted
inner products of e,A1,A2,A3, and stationary candidates solve a degree-five
polynomial. Positivity of pi(t) adds its own boundary constraints. These are
joint optimization weights of a declared finite state model; changing them is
not automatically a valid posterior Monte Carlo transition. An H-dependent
softmax gate or a changing learned image representation requires its actual
nonpolynomial response evaluation instead of this polynomial identity.

A practical whole learner may use sequential convex blocks plus an exact joint
proposal and native-risk acceptance, with the same saved H-only response and
fitting-only patient weights. The unchanged parameters are a feasible option,
so exact minimization cannot increase this fitting risk; regularization must be
included in both comparison and acceptance if used. A strong direct native-risk
control remains necessary to establish whether molecular sharing improves
out-of-patient prediction. Finite adequate fitting, source activity integration,
representation learning and state-complexity choice remain to be jointly designed
after all requested original learning. No new experiment is released here.


## V057 function-preserving program split and second-order native descent / 2026-11-12

Original learning input: Euler pp34-57 separates amplitude from direction,
controls error relative to a growing reference, and transfers an operation
between stages while preserving the hypotheses needed by the next stage.
The following finite factor operation is our construction, not a transfer of
Euler blowup or a claim of new factorization theory. It completes a concrete
escape direction left open by the V056 joint-risk line formula.

Let the saved H-only response be mu=S W Theta, S>=0 fixed fitting-only image
features, W row-simplex and Theta positive. Replace one column w of W and its
profile row theta by two columns w/2,w/2 and identical rows theta,theta. The
response is exactly unchanged for every H, including unseen patients; the
row sums and positivity constraints are preserved. Duplication alone adds no
prediction capability in use. Now change the two columns to w/2+t u,w/2-t u,
and their profiles to theta+t v,theta-t v. Their total contribution is

    (w/2+t u)(theta+t v)+(w/2-t u)(theta-t v)
      = w theta + 2 t^2 u v,
    mu(t)=mu0+t^2 B,  B=2(Su)v.

Thus the first derivative of the entire response vanishes at t=0 while a
structured H-dependent molecular correction appears at second order. With
patient/observed-entry weights omega>=0, e=Y-mu0, c=<e,B>_omega and
b=||B||_omega^2, the exact native squared risk is

    R(t)=R0-2c t^2+b t^4.

If c>0, b>0 and a positive feasible interval exists, every sufficiently small
nonzero t reduces this fitting risk even though a first-order derivative at
the duplicated state is zero. The segment minimizer is

    t*=min(tau,sqrt(c/b)).

A finite nonnegative bound is tau=min_j:w_j,u_j applicable w_j/(2|u_j|),
min_g:v_g!=0 theta_g/|v_g|, and an explicit finite cap; rows with u_j=0 impose
no bound. If w_j=0, require u_j=0. For strict positivity use a fixed fraction
of the first crossing. Switching v to -v switches c and leaves b and the
symmetric feasibility bound unchanged. When c=0 this operation cannot reduce
risk; when b=0 the weighted response is unchanged. These cases follow from
the actual quadratic response, without a numerical fallback. Floating-point
implementation must evaluate the complete saved-query response before accepting.

For a proposed u, put a=Su, h_g=sum_n omega_ng e_ng a_n and
d_g=sum_n omega_ng a_n^2. For fixed t, an unconstrained optimal v is
v_g=h_g/(2 t^2 d_g) where d_g>0. To construct a direction before selecting t,
use v_g proportional to h_g/d_g, then apply the exact feasible line operation.
If d_g=0, h_g=0 and choose v_g=0. The upper envelope of available residual
alignment for that u is sum_{g:d_g>0} h_g^2/d_g; profiling this expression
selects a morphology-dependent direction within rows carrying the parent
program. Masked native weights make this a weighted low-rank approximation
problem, not automatically an ordinary SVD. Full matrix/native-response scoring
retains cross-gene and shared-source terms at their actual observation weights.

Finite learner integration: fit an existing feasible state; compute its full
native residual using fitting patients only; propose occupied-program splits;
choose u,v by fitting-only residual alignment; select the analytic feasible
step; recompute the whole risk; retain a split only against its declared state
complexity cost and subsequent finite optimization. With penalty lambda per
added program, acceptance requires actual risk reduction greater than lambda;
otherwise the unsplit state is retained. Source activity or posterior weights
that change with this proposal must be recomputed: the formula above applies
to fixed S and the declared deterministic/fixed-mixture response. For a finite
joint mixture, split within a state and multiply its B by its fixed mass, then
form risk from the combined response, as in V056. A changed posterior law is
a separate inference operation, not licensed by this factor identity.

The operation links image-conditioned participation and molecular profile
contrast through one shared direction. It addresses a representational and
optimization seam, not independent evidence that the fitted contrasts are true
cell states. It belongs to the lineage of function-preserving model expansion
and low-rank residual fitting; closest-original comparisons remain to be read
before a novelty claim. With fixed S, every resulting mean remains in the
same direct coefficient class S C with C=W Theta>=0. Consequently an adequately
optimized unrestricted same-S nonnegative native-risk reference can match or
beat its unpenalized fitting optimum. Any useful held-patient advantage must
come from structured sharing, state-complexity selection, or a changed lawful H
representation, and must survive that strong reference. No new model experiment
is started. This construction supplies a usable direction/feasibility/step/saved
response seam for the whole learner while full-source reconstruction continues.


## V057 original splitting lineage and coupled finite refinement / 2026-11-12

Originals now read: Net2Net, arXiv1511.05641v4, all12pages/6figures;
Liu/Wu/Wang, NeurIPS2019 Splitting Steepest Descent, all11main+12supplement
pages/8figures, and all18author repository files at6458fd1bed24640e286f2370e62fe700d01986e5.
Exact source identities and coverage are in learning_progress_v048.json.
Net2Net supplies function-preserving expansion. Splitting Steepest Descent
already supplies symmetric offspring and second-order descent; our previous
split is a constrained bilinear specialization of that lineage. Its potential
use lies in complete molecular learning and native prediction, not renaming
this known expansion principle.

For theta=(w,profile) and sigma_ng(theta)=(S_n w) profile_g,
let C=S^T(omega elementwise e). The source splitting matrix specializes to

    K = -2 [[0,C],[C^T,0]].

Choose offspring perturbations plus/minus t(2u,v) with equal averaging weights.
Then (t^2/2) delta^T K delta=-4t^2 u^T C v=-2c t^2, exactly the leading
term derived above. Positivity/simplex boundaries restrict the admissible
splitting directions; an unconstrained minimum eigenvector need not be usable.
The source's asymptotic splitting independence holds at second order. It does
not license deleting finite-update interactions in the actual native risk.

A complete joint finite update is available when distinct parent programs are
split once each, their directions fixed, and S and mixture masses fixed. Write
B_k=2(Su_k)v_k and z_k=t_k^2. Since each split preserves its parent's total
participation, the simplex condition still holds jointly. The full response is

    mu(z)=mu0+sum_k z_k B_k,       0<=z_k<=tau_k^2.

Define b_k=<e,B_k>_omega and Q_kl=<B_k,B_l>_omega. The exact finite objective is

    R(z)=R0-2 b^T z+z^T Q z,      Q positive semidefinite.

Therefore the joint refinement over these proposed directions is a box-constrained
convex quadratic problem. For Q_kk>0, an exact coordinate minimizer is

    z_k=clip((b_k-sum_{l!=k}Q_kl z_l)/Q_kk,0,tau_k^2).

A zero diagonal implies B_k=0 on the weighted observed entries and hence b_k=0;
it cannot reduce this fitting risk. Finite cyclic coordinate minimization can
stop using its actual projected stationarity residual/work cap and retain its
last feasible state. Convergence or global optimality of an incomplete numerical
solve is not assumed. The full response and objective are recomputed before
acceptance. All cross terms are retained, so two individually attractive splits
cannot silently count the same explainable residual twice. For example B1=B2
makes risk depend only on z1+z2; independent line optima can overshoot, whereas
the joint quadratic has precisely that shared direction.

The saved child factors use sqrt(z_k), with paired signs fixed by each direction.
Zero z_k leaves its parent unsplit. These saved factors reproduce the selected
mu(z) on any lawful H with the same dictionary operation. For a fixed selected
set, this supplies a complete finite optimization and deployment interface.
Charging a fixed cost per added program turns selection into a separate discrete
problem; compare actual risk reduction to that cost and record the selection
rule. A continuous sparsity penalty lambda sum z_k is a different objective,
not equivalent to a program-count penalty. Refit all surviving programs after
selection so early splits do not permanently freeze earlier errors.

Two source corrections reinforce exact evaluation. The main2019 theorem2.3
prints a minus before negative lambda_min in its final decrease; the supplement
correctly yields +epsilon^2 lambda_min/2. In supplementA.3 the squared mean
E[a]^2 is replaced by E[a^2] as an equality. With sigma(theta)=theta,
Phi(f)=f^2, rho=delta0 and offspring plus/minus epsilon, the former is0 and the
latter epsilon^2. The correct first curvature term is Phi''(f)(E[a])^2;
for the full vector response it is the norm of the averaged response derivative,
not the average squared norm. Uniform derivative bounds can still bound the
remainder. These explicit repairs preserve the useful splitting mechanism.

The default author code uses ReLU forward values with a softplus curvature
surrogate and selects a fixed quantile without an explicit negative-eigenvalue
cutoff. Our operation instead has its exact bilinear count response, feasible
finite step and complete weighted risk. This is an implementation/mathematical
adaptation, not an established publication-level innovation or patient benefit.
Next integrate this operation with the lawful H representation and shared-state
inference already constructed; resolve which learned structure supports unseen
patients and compare against the strongest direct same-information operation.


## V057 positive response expansion beyond the fixed dictionary / 2026-11-12

Firefly2020 main11pages/supplement3pages/all6figures and10public repository
files at ebb069d74476ee88020f4565119ca8062117d6fa are now fully read.
Its constructive addition is to search both local offspring and genuinely new
functional directions, with small amplitudes preserving proximity to the old
predictor. Here is a finite positive-response realization that addresses our
fixed-dictionary limitation and remains compatible with the joint split above.

Let f_j(H)>=0 be complete proposed H-only native-response branches, trained
and selected only on fitting-patient information. They may use distinct lawful
measure-equivariant morphology representations. Let mu0(H) be the existing
response and B_k(H) its fixed feasible paired-split directions. Choose
alpha_j>=0, lambda=1-sum_j alpha_j>=0, and amplitudes satisfying

    0<=z_k<=lambda*tau_k^2,
    mu(H)=lambda*mu0(H)+sum_j alpha_j*f_j(H)+sum_k z_k*B_k(H).

For lambda>0 this is exactly

    mu(H)=lambda*[mu0(H)+sum_k (z_k/lambda)*B_k(H)]
          +sum_j alpha_j*f_j(H).

The bracket is the feasible old-program split predictor with
t_k=sqrt(z_k/lambda), so positivity follows for every H satisfying the saved
representation contract, not only on fitting observations. When lambda=0,
the inequalities force z=0 and only the new positive branches remain. This
boundary has a direct model interpretation; no division is needed there.
The simplex/polytope constraints are linear in (alpha,z). Since

    mu=mu0+sum_j alpha_j*(f_j-mu0)+sum_k z_k B_k,

the complete masked patient-weighted native risk is one convex quadratic in
(alpha,z), with the full Gram matrix of those response directions. This
joint step balances replacement, old-program refinement and new representation
without separately subtracting intensity and repairing negative counts later.
It is a constrained mixture/expansion operation, related to boosting and
function-preserving growth; mixture algebra alone is not a novel biological
mechanism. The candidate branches must supply the actual new task capability.

Persist branch parameters and their image preprocessing/dictionary/state laws,
alpha, lambda, and the selected old split factors. At query time evaluate each
branch from H and saved fitting state, then combine the nonnegative responses.
No target RNA, target patient ID learned lookup, or task-selection oracle enters
the operation. A genuinely H-dependent mixture gate changes the fitting problem;
its nonlinear parameters require their own full response update. A component
mean must still be E[W Theta] when its molecular state is joint, rather than a
product of separate posterior means. The finite convex step assumes these
component response operators are fixed during that step, then permits later
whole-branch refitting with actual native-objective comparison.

This creates an explicit whole-learner alternation: learn lawful morphology and
joint molecular branches; propose local program splits and nonlocal morphology
responses; solve their coupled finite native-response problem; charge declared
complexity; consolidate/refit accepted structure; persist the identical H-only
query operation. It cannot yet claim a better learned branch or a patient gain.
A strong comparator must receive the same candidate feature/response information
and comparable optimization opportunity. Same-S direct regression remains the
control for local splits; when representation changes, comparing only against
that older restricted dictionary would misattribute the source of improvement.

Source-guided repairs affect concrete operations. Greedy individual score sorting
is not generally exact with simultaneous layer and neuron-count constraints:
with one layer and two neurons allowed, a layer offering score10 loses to a
second layer offering9+9 although greedy selects10 first. Use an explicit
feasible selection rule and compare the resulting complete objective, or solve
the small grouped discrete problem when justified. Also the public Firefly width
path scores alpha=1 with granularity forced to1; it does not implement the
advertised multipoint integrated gradient literally. Its NASH loop never updates
best_acc, so a later positive-accuracy candidate overwrites an earlier better
one. These specific source facts inform a faithful strong comparator and exact
response evaluation; they do not negate the useful expansion principle or prove
which code generated the published figures. No author or VirtualST model run
was started during this reading and derivation.


## V057 distribution-preserving molecular expansion and coupled contrast / 2026-11-12

The preceding finite response expansion must respect the original molecular law.
Net2Net preserves a deterministic function; duplicating uncertain programs with
fresh independent draws does not automatically preserve our predictive count law.
This is the same distinction that motivated the original token-duplication repair.

Let Z=(W,Theta,e,scope,...) be one joint fitted molecular state and let its
conditional Poisson intensity be Lambda_ng(Z,H)=e_dg[S(H)W Theta]_ng.
Define a split by a deterministic pushforward T of this same state: replace a
parent column w by w/2,w/2 and its profile theta by theta,theta, while retaining
the same source activity and all other variables. Then

    Lambda(TZ,H)=Lambda(Z,H) for every state Z and lawful H.

Consequently integrating any conditional count-event probability against the
pushforward of the original joint state law gives exactly the original joint
predictive distribution. This preserves every finite-dimensional count moment,
not just its mean. Drawing two independent child profiles with the parent's
marginal law instead changes covariance: for a scalar random rate Theta,
(w/2)Theta1+(w/2)Theta2 has variance w^2 Var(Theta)/2, whereas w Theta has
variance w^2 Var(Theta). No additional observation justifies this halving.
The offspring map at zero amplitude therefore retains dependence explicitly.

To introduce a useful new contrast, let the split use jointly specified
U(Z),V(Z), or additional paired contrast variables with a declared conditional
law. At each Z form w/2+tU,w/2-tU and theta+tV,theta-tV. Statewise positivity
and simplex constraints are the same as above. The exact new conditional mean is

    E[mu_t(H)] = E[mu_0(H)] + 2t^2 S(H) E[U V].

Independent centered U and V make E[UV]=0: such noise can alter uncertainty
without improving the squared-error Bayes action. The task-relevant construction
is a learned coupled image-participation/molecular-profile contrast, not mere
independent jitter or duplicated random factors. For fixed finite joint states
Z_m with masses pi_m, B=2S sum_m pi_m U_m V_m; all positivity bounds must hold
for each retained state. The previous coupled quadratic then uses this averaged
B before taking its norm, preserving cross-state contributions. One common t
has a feasible limit given by the minimum statewise bound; if that limit is
zero, that proposed common-direction operation is unavailable. A state-specific
amplitude is a different declared parameterization with its own full response.

This defines a coherent predictive mixture after expansion, but it is a changed
model law. Optimizing its directions or masses against native risk does not
make them posterior draws from the original Dirichlet/Gamma model. Two valid
routes remain distinct: (i) specify and fit a new joint contrast prior/likelihood,
with its actual posterior inference; or (ii) learn a finite positive predictive
mixture directly under the native-risk objective while retaining the original
posterior as its initial state distribution. The latter has a complete finite
response update above; the former needs a new posterior transition or integration
rule. Neither route silently replaces the initial posterior by independent child
priors. New-source activity is still marginalized under the declared lawful
source model, and target RNA is never a query input.

For point prediction, save C=sum_m pi_m W_m Theta_m for each accepted branch
and the branch/image operators; then S_query C remains the exact finite-mixture
mean. Persist full joint states only when claiming or querying the corresponding
count distribution/covariance. Their storage is a separate capability from mean
prediction. This repair closes a concrete learning-to-deployment seam and tells
us which contrast must be learned to affect the target. Useful contrast learning,
source generalization and the full original-reading queue remain active; no new
model fit or efficacy claim follows from the pushforward identity.


## V058 H-conditioned joint-state learning and residual-coupled expansion / 2026-11-12

DestVI transfers a cell-type-conditioned expression decoder and infers local
continuous states from observed spatial RNA. The pinned reproduction code and
four simulation notebooks make the operative seam explicit: spatial RNA,
observed library and sometimes neighbor RNA enter the query. The transferable
operation is a shared state coordinating composition and molecular response.
For this project the state-selection operation itself must be learned from H.
The following is a constructed predictive-mixture route, not an assertion that
these learned states are posterior samples of the original Gamma/Dirichlet law.

Let s_i be the existing normalized image-distribution representation and let
h_i=psi(s_i,whole-image-context) be a saved deterministic H-only feature map.
For each finite state m retain row-simplex W_m and positive Theta_m, and define
f_im=s_i W_m Theta_m. Learn pi_im=softmax_m(a_m^T h_i+b_m). One state index
selects the complete pair (W_m,Theta_m), giving

    mu_ig = sum_m pi_im f_img.

Do not replace this by (sum pi W)(sum pi Theta): that operation includes
cross-state products absent from the specified mixture. A new-source activity
with independent mean1 is integrated as before; no query RNA-derived library
or learned target-source lookup is supplied. H token duplication with split
statistical weights still leaves the whole operation unchanged when psi depends
only on the invariant image measure and declared geometry/context.

Use the patient-weighted masked native risk R=sum_ig d_ig(mu_ig-y_ig)^2,
with d fixed by the original endpoint and fitting patients. A finite whole-
learner alternates gate and positive response updates against this same mean
risk. With r_ig=mu_ig-y_ig and logits l_im, the exact gate derivative is

    dR/dl_im = 2*pi_im sum_g d_ig r_ig (f_img-mu_ig).

Thus dR/da_m=sum_i h_i*dR/dl_im. For fixed gates, define
D_m=diag(pi_:m)S. The response gradients are

    dR/dW_m = 2 D_m^T (d*r) Theta_m^T,
    dR/dTheta_m = 2 W_m^T D_m^T (d*r).

Project W rows to their simplex and Theta to the declared nonnegative domain,
with a positive interior parameterization if the subsequent count law requires
strict positivity. Compare the complete objective after each finite proposed
update, using a prospectively bounded line search and optimizer budget. These
are optimization operations, not a claim of global convergence. An optional
count-mixture likelihood or RNA teacher changes the objective/information
contract and must be declared separately; neither is needed to define this
native-risk learner. Averaging component losses would instead add the
component-disagreement penalty sum d*Var_m(f_img), changing the estimand's
training operation. Optimize the deployed mixture mean directly here.

A concrete coupled-contrast proposal is now available. Let r=y-mu and form
A_m=S^T diag(pi_:m)(d*r). For a parent program in each state, the split
(w_m/2 +/- t u_m, theta_m +/- t v_m) changes the mean by
B_i=2 sum_m pi_im (s_i u_m) v_m. The residual correlation is exactly

    <r,B>_d = 2 sum_m u_m^T A_m v_m.

A leading singular-vector pair of A_m supplies a correlated proposal, followed
by statewise scaling to the explicit parent positivity box. This is a finite
proposal, not the solution of the constrained rank-one problem. It gives a
specific way to learn image-participation/molecular-profile contrast from
remaining fitting error, replacing independent centered perturbations whose
mean response is zero. When a parent has zero mass/profile entries, the box
restricts its support; a positive nonlocal branch supplies expansion outside
that support. Several proposals enter the full coupled Gram quadratic from
V057, with z=t^2 and all cross terms retained. A common mixture replacement
lambda and alpha keeps 0<=z_k<=lambda*tau_k^2. Gates and component maps are fixed
while solving this subproblem; afterwards a whole-branch update recomputes the
actual objective rather than retaining stale response directions.

Finite operation: initialize from an existing saved positive state/mixture;
learn the H gate and state factors; compute fitting residual correlations;
propose bounded coupled splits and positive H-only branches; optimize their
joint constrained response amplitudes; consolidate/refit accepted structure;
retain the declared best fitting-selection state under the fixed internal
selection policy. All opportunity, stopping and group split choices precede a
real study. No target evaluation observation participates in proposal learning.
This closes the missing contrast-learning rule at construction level while
leaving actual input optimization and source generalization to later evidence.

Persist the H preprocessing/psi, gate coefficients, each C_m=W_m Theta_m and
accepted positive branch/split representation. Query computes sum_m pi_m(H)S(H)C_m.
Unlike the constant-mass case, one global C=sum pi C_m is insufficient when
pi depends on H. Full factors/joint states are additionally needed for molecular
component or count-distribution queries. Point prediction costs O(NVMG) by a
direct contraction, or O(NM(VR+RG)) using factors; stream states to avoid an
N-by-M-by-G persistent tensor. This changes the saved-query contract explicitly.

The same-H direct nonlinear predictor and an equally optimized H-gated response
mixture are essential distinct comparisons. The mere gating/factorization
form is established mixture-of-experts structure; a substantive contribution
must arise from the coupled molecular operation and demonstrate useful benefit.
No new model experiment was performed in deriving this operation.

Source reconciliation: main-result notebook cells20/28/44 aggregate ct0..ct4
and proportions. These particular outputs do not consume the later mislabeled
ct_long/allct columns. Supplement plots use specified short-list ct columns.
The in-place subtype aggregation remains a separate upstream issue. Cached
notebook outputs and static code do not establish which revision produced a
published result. Spatial-prior notebook uses50 lambda values from1e3 to1e9,
while the read supplement specifies a different upper endpoint; preserve both
versions. Its loop called seed does not set a random seed, KMeans partitions
are constructed but unused in the shown training, and the held-gene phase
explicitly fits eta/beta to held genes. These facts guide faithful comparisons,
not claims that the author's biological findings have been refuted.


### Source-activity coupling for the V058 predictive learner

The H-gated predictive construction must retain the source-activity correction
that supplied the earlier invented positive witness. Directly fitting mu to all
source-specific counts would discard that operation. A complete alternative to
claiming a Bayesian posterior is a penalized predictive learner with positive
fitting-source nuisance activity. For a declared scope (none, shared or gene),
let e_dg be1, e_d, or a fitted e_dg and minimize

    L = sum_ig d_ig (e_d(i),g mu_ig - y_ig)^2
        + sum_dg kappa_dg (e_dg-1)^2 + Omega(model).

Count masks and patient weights are exactly those in d. kappa>0 is a declared
fitting-only regularization parameter. For gene scope the exact conditional
coordinate optimum is

    e_dg = [sum_{i in d} d_ig mu_ig y_ig + kappa_dg]
           / [sum_{i in d} d_ig mu_ig^2 + kappa_dg].

Nonnegative counts and means make this strictly positive. Shared scope uses
the corresponding sums across all genes and one penalty per source; none sets
e=1. An unobserved source-gene coordinate returns1 by the objective itself.
This is a regularized squared-risk nuisance update, distinct from the original
Gamma-Poisson posterior/source-scope averaging. Retain the Bayesian operation
as a separate candidate rather than labeling this coordinate update its sampler.

At fixed activity replace (d*r) in the preceding factor/gate derivatives by
Q_ig=d_ig e_d(i),g (e_d(i),g mu_ig-y_ig). For contrast proposals with residual
r=y-e*mu, A_m=S^T diag(pi_:m)(d*e*r), and the Gram matrix uses e*B directions.
The exact constrained quadratic and positivity bounds therefore remain usable.
Alternating exact activity updates, finite gate/factor updates and joint split
amplitudes decreases the same declared penalized fitting objective when each
accepted block is checked against it. A changed gate requires recomputing both
the residual and every split response, as before.

Deployment sets the unseen source's activity mean to1 and uses the saved H-only
mixture; no local outcome can estimate it. Scope/kappa, gate capacity and growth
selection must be decided by fitting-patient-grouped selection with nuisance
refitted inside each training fold, not by conditional fitting error alone.
With only two fitting sources in the fixed setup that selection has limited
support, but the operation remains concrete. A direct matched-H competitor
receives the same source-nuisance choices and tuning opportunity. Its removal
control e=1 isolates the activity operation; constant gates isolate state
selection; uncoupled splits isolate residual-dependent molecular contrast.
These specify comparisons for later concentration, not new experiments now.

Source learning also changes the mechanism-analysis operation. For a saved
molecular program contrast c_g, report its H-predicted value sum_g c_g mu_ig
and aggregate differences within real patient/source units. Monte Carlo draws
can estimate a model expectation/integration error but never add biological
replicates. Continuous state maps, composition maps and orthogonal measurements
remain distinct evidence channels. The DestVI LN/Tumor source uses varying
Gamma-draw counts and different negative-log conventions; reproducing those
operations faithfully is separate from adopting their inferential unit here.


### V058 exact overlap geometry for finite molecular expansion

Source: pinned NavierStokes/LocalResidualGrouping.lean removes nonlinear
cross-label transport using disjoint closed supports on the valid chart;
ActualBaseResidual.lean then keeps scaled pressure/error tied to the same
physical base. Transfer the support bookkeeping, not the fluid theorem.
For our proposed native-response directions B_k define fitting support
I_k={(i,g):d_ig>0 and e_d(i),g B_k,ig is nonzero}. The quadratic Gram entry
G_kl=sum_ig d_ig e_d(i),g^2 B_k,ig B_l,ig vanishes when I_k and I_l are disjoint.
An overlap graph therefore specifies exact off-diagonal contractions. Stream
only intersecting support blocks; solve the same coupled positive-amplitude
quadratic, including global mixture constraints. Disconnected Gram blocks do
not automatically imply independent optimizations when they share lambda or
a complexity budget. Dense softmax gates usually overlap everywhere, so a
numerical small value cannot be silently treated as mathematical zero.
A new branch can instead declare a compact-support H-feature gate and its
outside-support behavior at construction time; boundaries retain any overlap.
This supplies an exact computational simplification for genuinely local
contrast families while preserving the full objective of the whole learner.
The support graph is model-response geometry, not measured molecular adjacency
or evidence that two tissue states are independent.

The V058 invented derivative check of gate/W/Theta with source activity gave
maximum absolute errors2.38e-9,1.19e-9,1.69e-9; the activity normal-equation
residual was1.78e-15. It used seed405, five invented rows, no real arrays and
no model fit. Receipt: work/research_hub_20261016/hub058_joint_gradient_check.json.
These validate the specified local algebra only. Full implementation and real
source-transfer benefit remain subsequent research steps.


## V058 profiled source activity and a tight quadratic update / 2026-11-13

The earlier source-activity coordinate can be eliminated exactly from the
predictive objective, which makes the learning operation and its geometry
explicit. Within one fitting source-gene block write x_i=mu_ig, weights d_i,
observed counts y_i and kappa>0. Define

    A(x)=sum_i d_i x_i^2+kappa,
    B(x)=sum_i d_i x_i y_i+kappa,
    C=sum_i d_i y_i^2+kappa.

Then L(x,e)=A e^2-2B e+C and e*(x)=B/A>0 for nonnegative x,y.
The exact reduced objective is F(x)=C-B(x)^2/A(x). Sum this quantity over
source-gene blocks (or use one sum over all genes for shared activity), then
add the same declared model penalty. No activity posterior is asserted.
The derivative follows the envelope identity:

    grad_i F=2 d_i e*(e*x_i-y_i).

With v_i=d_i(2e*x_i-y_i), its Hessian is

    Hess F = 2 e*^2 diag(d) - 2 v v^T/A.

The negative rank-one term is the response of the fitted nuisance variable.
Consequently the reduced source objective need not be convex even though the
conditional x objective is quadratic. For example, y=(2,0), d=(1,1), kappa=1,
x=(0,0) gives e*=1 and Hess diag(-6,2). A nearby positive point retains a
negative direction. The previous convex amplitude subproblem is therefore
valid only with activity fixed during that subproblem; it must not be called
an exact quadratic solution of F.

A complete useful update is nevertheless available. At current x0 compute
e0=e*(x0). For every feasible response x, F(x)<=L(x,e0), with equality at x0
and equal first derivatives there. The fixed-activity constrained Gram
quadratic is thus a tight upper-bound surrogate. If an accepted finite update
satisfies L(x1,e0)+Omega1 <= L(x0,e0)+Omega0, exact reprofiling gives

    F(x1)+Omega1 <= L(x1,e0)+Omega1
                    <= F(x0)+Omega0.

This is a monotone majorization-minimization operation for the specified
penalized fitting objective. It requires neither a generic convexity claim
nor an approximate nuisance optimizer. All common gate, positivity, mixture
and coupled-split constraints from V057/V058 remain in the amplitude step.
After a gate/factor/branch change, recompute the complete x and e*; an activity
value estimated for a previous response is not the new optimum. Stop according
to the declared finite optimization budget and response-objective change, not
factor-coordinate movement. Conditional numerical improvement remains fitting
evidence, not patient generalization.

For fixed candidate response directions x=x0+D z, precompute within each
source block a0=sum d*x0^2+kappa, a1=D^T diag(d)x0,
A2=D^T diag(d)D, b0=sum d*x0*y+kappa and b1=D^T diag(d)y.
Then A(z)=a0+2a1^Tz+z^TA2z and B(z)=b0+b1^Tz. Evaluate the exact profiled
objective from these small sufficient contractions after each finite surrogate
step without rereading individual count rows or materializing every branch
prediction. The overlap support graph still identifies exact zero entries in
A2, while the profiled rank-one coupling can connect otherwise disjoint
response directions sharing one nuisance activity. Retain that coupling in
exact scoring; independent block solves require genuinely separate nuisance
and feasibility constraints.

Persist only the accepted H-response/gate state for unseen-source point
prediction (activity mean1); retain fitting-source e* and reduced-objective
summaries as optimization provenance. The strong same-information direct
predictor must receive this identical profiled-source fitting opportunity.
This integrates source activity with coupled native-response growth instead
of treating the source correction as a post-hoc calibration stage.


### V058 coupled source-response curvature escape / 2026-11-13

Monotone fixed-activity majorization does not by itself resolve all stationary
points of the full predictive learner. An exact constructed example exhibits
the missing operation. Use two fitting sources with one scalar observation
each, y1=y2=2, d1=d2=1, kappa1=kappa2=1. Let a lawful scalar H feature take
values+1 and-1 on these two observations and use mu1(z)=0.1+z,
mu2(z)=0.1-z with |z|<0.1. At z=0 both profiled activities are120/101.
The profiled gradient in z is zero by exchange symmetry, but the second
derivative is -6856000/1030301, approximately-6.65437. This is a restricted
profile maximum and a saddle of the full joint (z,e1,e2) objective: both
activity derivatives vanish and their conditional curvatures are positive.

The conditional fixed-e quadratic minimizes at z=0 and rejects either signed
move. At z=1/20 its value increases from7.1485148515 to7.1555729830. Exact
reprofiling instead lowers the objective to7.1402057204, an exact improvement
137640/16564909. This invented two-source witness proves an optimization trap
for that restricted update, not a biological gain or a reason to expand data.
Receipt/checker: work/research_hub_20261016/hub058_profile_saddle_witness.json/.py.

For a fixed feasible response family x_b(z)=x_b0+D_b z in source block b,
the reduced Hessian in amplitude coordinates is

    H_z = sum_b [2 e_b^2 D_b^T diag(d_b) D_b
                  - 2 c_b c_b^T/A_b],
    c_b = D_b^T [d_b*(2e_b*x_b-y_b)].

Only one rank-one correction is needed per nuisance-activity block. Hessian-
vector products use the same Gram contractions and c_b already present in the
profiled score; no dense observation-by-observation Hessian is needed. Shared
source activity gives one block per source; gene-specific activity gives one
per source-gene. Keep the actual declared mask and patient weights in each.

Add a finite coupled-curvature proposal to the same complete learner. After
conditional updates, inspect feasible directions of the current amplitude
polytope using the profiled gradient and H_z. A negative eigenvector is a
proposal, not automatically feasible at a positivity/simplex boundary. Select
a direction u within the permitted tangent constraints; explicitly evaluate
u^T H_z u and g^T u after any projection. For a direction with negative
curvature and nonpositive first derivative, calculate the allowable step from
the same full-state positivity/mixture bounds. Evaluate a prospectively bounded
sequence of steps using the exact rational block score C-B^2/A, reprofile
activity for each response, and accept only an actual improvement of the same
penalized objective. On a fixed-structure slice the discrete structure cost
is constant; differentiable penalties contribute their own derivatives.

This is a joint activity-response update rather than a separate calibration.
It repairs the witnessed alternating-optimization trap while preserving the
H-only deployed mean. A finite search may still fail to find a useful direction;
no global optimizer or completed fitting is claimed. A matched direct-response
control receives the same profiling and curvature opportunity, so future gains
cannot be credited to an optimizer advantage denied to the comparator. Keep
conditional-stationary, profile-stationary and budget-limited states distinct
when diagnosing future fits. No new model experiment was run here.
