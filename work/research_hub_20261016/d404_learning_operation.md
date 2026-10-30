# D404 learning operations: observed-count risk and analytic variational fitting

## V038 continuation: original learning that changes the comparison

The scene/inverse derivations below retain their tested scope. Current predictive
learning is in d404_scientific_integration.md and the two v038 owner records.

- Morgante et al., PLOS Genetics2023, main Methods188-220, DOI
  10.1371/journal.pgen.1010539: covariance-mixture effect priors, variational row
  updates and missing data are established. Weighted Gibbs squared risk alone is
  algebraically a working weighted Gaussian likelihood. The transferred sharing
  operation is a strong reference until a substantive useful difference exists.
- Official R/compute_covs.R, renamed stephenslab/mr.mashr, Git blob
  f8b47ee6008d1407c6bf767ebcfde0a29d76ca3a, read by root: its covariance builder
  uses coefficient estimates/SEs/residual correlation, PCA/FLASH/empirical starts
  and calls extreme deconvolution. A naive noisy PCA is not this strongest
  comparator. Only this file, not the full package/solver, was inspected. Primary:
  https://github.com/stephenslab/mr.mashr/blob/master/R/compute_covs.R .
- Diedrichsen/Kriegeskorte2017, author PDF pp15-16 Eq23 and pp12-13 Eq13,
  https://www.diedrichsenlab.org/pubs/Representational_analysis.pdf : independent
  partition products and prior-weighted encoding are established. Official
  pcm_estGCrossval.m, blob28c77fca26c02c97baee659f415fec8ba790edb2, read in full,
  already supports design-dependent combination and nuisance intercepts. The
  proposed native-count operation uses common H-basis conditional OLS across
  nonmatched source designs; it does not invent crossvalidated second moments.
  https://github.com/jdiedrichsen/pcm_toolbox/blob/master/pcm_estGCrossval.m .
- Stringer et al2019, PMC6642054 main text144-150 read by root: cvPCA uses
  matched repeated stimuli; full Methods/code were not read. This is a limited
  comparison lead, not a transferred theorem for unpaired native tissue sources.
- Sigrist, GPBoost, JMLR2022 Sections2.1/2.2.1 read by owner (not a full root
  code audit): zero-mean grouped effects alter fitting covariance. Native GLS
  specializes that known family and its gain must include target count variance.
  https://www.jmlr.org/papers/volume23/20-322/20-322.pdf .

The mr.mash supplement PDF route failed; no supplement reading is claimed. The
old alpha GitHub route required canonical-name recovery before the connector
could read the public source. No package/install/download/execution of author
code occurred. These exact read depths do not constitute a new complete survey.

CURRENT unresolved scientific difference: source-replicated output geometry
avoids an explicit within-source error covariance model, while requiring unbiased
shared conditional operators, independent sources and adequate design rank. Its
proper competitors include noise-aware deconvolution/adaptive multivariate
shrinkage and the matched PCM transfer, not only self-product PCA. Complete
formula/oracle checks cannot establish native-risk improvement.

## Preserved earlier scene/inverse operations

Status OPEN_CONSTRUCTION. Scientific derivations only: no source, data, scientific
run, runtime qualification or pilot. Both full outcomes and >=20% real grouped
criterion remain unproven. These calculations do not substitute for real results.

## Scene transfer learns a count-risk tradeoff, not just a geometric permutation

The previous deterministic chain example compared transferred means. Actual bank
entries are noisy observations. Under a specifically constructed independent
Poisson law, reference Ya~Pois(a),Yb~Pois(b), and independent query observations
with those means, define S=a+b,D=(a-b)^2. The local ambiguous predictor averages
the two reference counts; hard correct correspondence copies the matching count.
Their average observed-count MSEs are

    Rlocal=3S/4+D/4, Rjoint=S.

Correct geometry helps only D>S. Under this law a20% improvement requires D>=2S.
For the invented [0,10,20] chain the three-site risks are95/3 and20, not zero.
Unknown orientation reversal with probability p changes Rjoint to S+pD; for10/20
positive gain requires p<.175 and20% requires p<=.08. This is an analytic scenario,
not an estimate of assay noise, real alignment accuracy or real20% improvement.

The complete repaired transfer estimator computes local l and joint j from the
SAME bank/masks/fallback, then retains bounded contrast:

    mu=l+gamma(j-l), 0<=gamma<=1.

Shared-bank covariance cannot be discarded. The two-site risk is

    Rgamma=3S/4+S gamma^2/4
       +D[(1-p)(1-gamma)^2+p(1+gamma)^2]/4.

Its illustrative oracle gamma is clip[D(1-2p)/(S+D),0,1]. At10/20,p0 the oracle
is10/13, giving735/26 per nonzero site. Deployment never receives a,b,p or target
RNA; the oracle only explains the bias/variance mechanism. Count overdispersion,
donor correlation, missingness and RNA-adaptive learned weights invalidate naive
substitution of this Poisson formula as an unbiased real risk estimator.

Preferred low-complexity learning uses fixed gene groups and exact profiling.
For fixed matching parameters theta and delta=j_theta-l_theta, minimize

    sum_observed W(Y-l_theta-gamma delta)^2 + lambda_gamma gamma^2.
    gamma*=clip[sum W delta(Y-l)/(sum W delta^2+lambda_gamma),0,1].

lambda_gamma>0 makes the scalar optimum unique and has count-squared units under
the stated normalized native weights. At that fixed theta, fitting data risk does
not exceed the same local branch: gamma0 is feasible. This says nothing about held
groups, a separately optimized strong control, or success of finite theta learning.
The exact profiled objective permits its envelope/Danskin theta derivative; this
does not justify detaching finite correspondence, scene gates or qualified scalar
overlap projection. The finite outer learner profiles at every theta iterate and
saves its terminal/selected gamma and source bank. Query is H-only plus that fitted
artifact. Inner-bank2 versus deployed-bank3 changes variance/calibration and remains
a transfer limitation. A contextual retrieval control gets identical profiling.

No extra sum(q^2 Yref) penalty is silently appended: the episodic raw-count loss
already contains reference noise and the bank weights may depend on fitting RNA.
Independent query-group exclusion is still required for any later assessment.

## Inverse learning has an analytic conditional count objective

The inverse query uses exact Gaussian conditioning and an analytic native count
mean under its declared model. Fitting count data produces a non-Gaussian posterior;
the training-only Gaussian q is an approximation and is not used at query.

For a Gaussian log rate T~N(t,s^2) and clipped log bounds [a,h], let
alpha=(a-t)/s,beta=(h-t)/s. Direct integration gives

    EclipT=a Phi(alpha)+t[Phi(beta)-Phi(alpha)]
              +s[phi(alpha)-phi(beta)]+h[1-Phi(beta)].
    E_q logPois(y;expclipT)=y EclipT-EexpclipT-logGamma(y+1).

Together with the previously derived bounded-lognormal mean and Gaussian KL, all
terms are deterministic. At s0 use the corresponding clipped deterministic value.
This removes unnecessary Monte Carlo training estimates for this model; it does
not turn the variational lower bound into exact marginal likelihood.

Per fitting case choose free q=N(m,diag(d)+UU'), d strictly positive, with a small
prospective rank. Its cross-covariances must enter each linear log-rate variance.
For prior p_theta^H(Z|X)p(r)p(v), KL includes its FULL precision, mean and logdet.
Theta gradients include posterior mean AND covariance; phi parameters are separate
free coordinates, not a hidden function of theta. Seed small nonzero factors when
learning covariance directions; initializing all coupled factors at zero can
create an avoidable zero-gradient submodel.

The case-equal objective maximizes scaled conditional ELBO/O_c plus
eta logp(X_c)/(n_c F_c) minus gamma_count masked native mean MSE/O_c, minus declared
regularization. O_c scales likelihood AND KL equally. These are explicitly a
composite objective, not one joint evidence bound. Use a fixed finite simultaneous
full-batch Adam schedule and deterministic fitting-only selection. There is no
exact E-step, stationary-point or envelope claim. Save theta/model/solve schema;
q and optimizer are training-only. A true no-H-signal model returns an unconditional
count mean rather than borrowing the RNA-assisted fitting posterior at query.

Without clipping, shifting b by-delta/2 and private logvariance by+delta preserves
the mean. Native MSE alone cannot identify these components. Poisson factorial
moments may constrain total conditional variance under the model, but do not prove
technical-versus-biological decomposition in the current few dependent groups.
Image-coordinate normalization prevents automatic dimension dominance; it cannot
make high-variance stain a count-predictive shared factor. Eta0 and correctly
modelled image-private variation remain explicit nested choices.

Original method credit: Chiquet, Mariadassou and Robin, ICML2019, original Methods
2.1,3.1–3.2 equations1–6 (root and owner reading). Their Gaussian PLN variational
moments and optimization are known foundations, not new claims here. Their source
sampling offsets must not be imported as unavailable query library totals. Clipped
moments above are direct normal-integral algebra. Primary:
https://proceedings.mlr.press/v97/chiquet19a/chiquet19a.pdf . No official code audit.

## Gene-indexed precision is an alternative restriction, not free mean expressivity

A sparse/full gene-indexed latent log-rate prior is now constructed as an option,
not adopted by default. A long full-rank covariance can exceed a small-factor
JOINT-law family, but primary native MSE sees only the conditional count mean.
For z~N(mu,Sigma), x=C'z+eps with rank-h H observation, define B=Sigma C and
K=C'Sigma C. Then

    E[z|x]=mu+B(K+R)^-1(x-C'mu),
    diagVar[z|x]=diagSigma-diag[B(K+R)^-1B'].

The count mean uses these moments; a same-covariance conditional factor can represent
them. Improved covariance fit alone is not improved native MSE. A structured gene
precision may still help finite estimation by constraining B,K,diagSigma through
joint RNA observations, but shared capture can create spurious links. Precision
edges are not regulatory or causal relations. The option stays non-default until
its useful finite learning restriction is justified against strong alternatives.

## Current integration decision

Both operations now specify how native RNA supervision changes the actual learner,
not only what query operator exists. Scientific utility, posterior adequacy, finite
optimizer quality, real input instantiation and >=20% gain remain open. Do not
return to the parked encoder/CD engineering queue or release real validation from
these algebraic closures alone. Continue whole-operation learning/observation
construction and fair same-information comparisons under PLAN21/D404.
