# D405 programme algebra and conditional-allocation review

Independent read-only review. No real inputs, fitting, scientific gain, server,
install or Git operation. The review wrote only this file and its JSON receipt.
Previously pinned algebra checks were inspected, not rerun. Six additional tiny
invented counterexamples addressed missing input/zero-probability boundaries.

## Verdict and scope

The finite-discrete-source likelihood, source-level posterior factorization and
tight EM surrogate are mathematically correct for finite full-support inputs.
The Gamma KL, profiled local variational objective, envelope derivative and
sequential source-update/local-reprofile identities are also correct. These are
different source laws: the finite reference is not a continuous-Gamma exact
solver. It accepts natural H potentials and unknown emissions as arguments; it
does not implement the full H learner, patient partition, lawful save/query,
fitting-only initialization or full native-risk optimization. Dense Q*N*2^P
posterior storage and the retained autograd graph remain explicit costs. The
implemented edges are a chain (adjacent binary coordinates), a special tree.

Conditional-allocation refinement is valid under the stated source-joint
independence assumption, arbitrary positive L_s(H), block-shared Gamma U, and
fully observed auxiliary blocks. It does not extend to arbitrary missing genes
or gene-private Gamma factors. This correctness establishes no scientific gain.

## Exact-reference findings and repair evidence

At source SHA256 5b597d2972d321031766ed053d68a2948ad7e6c3c6e2e2df7afcf890e872d772:

1. **Accepted ranks silently changed the loss dimensions.** With P=1,G=2,N=1,
   b of shape (2,1), ordinary zero parameters and unit prior, source_joint
   returned shape (1,1,1,2), and exact_loglik returned shape (2), rather than a
   scalar. Source scales/weights of shape (1,1) were also accepted and produced
   a non-scalar log likelihood. Require vector b/scales/weights and positive
   support/gene counts. Root fixed these at ab0b43724be0d52b76c74f923be662b68aa30455a5273a4f454d55a9b3855672.

2. **Finite inputs could overflow within a support.** P=1,G=N=1, b=W=1e308,
   shape=scale=weight=1, y=0 yielded joint[-1e308,NaN] and NaN likelihood.
   Root now rejects nonfinite derived joint values at the same ab0b version.

3. **Zero-probability complete terms formed 0*(-inf).** The direct accepted
   joint=[[[0,-inf]]], log_source=[0] has NLL=0 and posterior v=[1],u=[1,0],
   but the surrogate returned NaN. xlogy protected entropy only. Root now
   requires finite full-support joint and normalized source vectors at ab0b;
   impossible-state -inf inputs are explicitly outside this reference contract.
   This is a valid repair for positive-parameter NB; it does not implement a
   general structural-zero model.

Two additional boundary findings at ab0b were repaired in the final version:

4. **Finite per-support values can overflow at source aggregation.** N=2,P=1,
   G=1,b=1e308,W=0,shape=scale=weight=1,y=0 yields finite joint values, but
   sum_i log a_i=-inf, exact_loglik=-inf and source posterior v=[NaN].
   The final version checks the source aggregate and returned posterior,
   rejecting overflow instead of returning nonfinite results.

5. **Positive finite shape does not ensure finite gradients.** N=P=G=1,
   eta=b=W=0, shape=1e-320, scale=weight=1,y=1 gives finite NLL about736.8272
   and dNLL/dshape=-inf. The final reference explicitly restricts shape>=1e-8
   and rejects this input without clamping. This numerical-domain restriction
   is not a universal finite-gradient certificate: fitting updates must still
   check their actual gradients, as the prototype finite updater does.

Final inspected exact core SHA256 is
ab81ec4ff54a1678c48e9ba69109c5b9f2c559b9b62d4fa20212d86369727c6a;
checker is 9920653b8bf735ed495bc24cc87fe6d40647c991d2da8096e958f4dec4ae6c28.
All six minimal findings are addressed by these boundary repairs. Root's final
version-pinned receipt reports20 PASS and preserves earlier13/17 records. This
review inspected the changes and receipt; it did not rerun that check suite.
The original valid-finite checks retain their version-specific evidence.

## Reconstructed identities

For h_qiz=log p_i(z|H)+log p(Y_i|z,t_q), let a_qi=logsumexp_z h_qiz.
Then log p(Y_s|H_s)=logsumexp_q[log omega_q+sum_i a_qi]. Conditional on source
q, configurations are independent; the exact posterior is v_q product_i u_qiz,
where v is the source softmax and u is the within-(q,i) configuration softmax.
The negative surrogate is

 Q=-sum_q v_q log omega_q-sum_qiz v_q u_qiz h_qiz
   +sum_q v_q log v_q+sum_qiz v_q u_qiz log u_qiz.

Thus Q+log p(Y)=KL(q_frozen||p_current), not a source entropy per support.
The posterior entropy has one H(v) per source. At the exact old posterior Q
touches the old NLL in value and derivatives. Source sharing cannot be replaced
by independent per-support source mixtures.

For local xi~Gamma(r,r), qxi=Gamma(a,d), the oracle KL is
 a log d-lgamma(a)-r log r+lgamma(r)
 +(a-r)[digamma(a)-log d]+(r-d)a/d.
Given t=E[T], ell=E[log T], B=E[lambda], e=E[log lambda], the local optimum
a=r+y,d=r+tB gives

 y(ell+e)-lgamma(y+1)+r log r-lgamma(r)+lgamma(r+y)-(r+y)log(r+tB).

The B derivative is -t(r+y)/(r+tB). All dispersion terms are required.
For source prior Gamma(k,k), holding qxi and qz fixed gives
alpha=k+sum y,beta=k+sum E[xi]B. A source coordinate update followed by local
reprofiling is variationally nondecreasing. This does not identify the exact
joint posterior or make the discrete and Gamma source models equivalent.

## Source-joint cancellation with arbitrary L_s(H) and shared Gamma

Write D_i=T_s U_i L_s(H_i), pi_a(z)>=0, sum_a pi_a(z)=1. Given D,Z,H,
the auxiliary genes are independent Poisson(D_i*pi_a(Z_i)). For a fully
observed block with N_i=sum_aY_ia,

 p(Y_i|D_i,Z_i)=Poisson(N_i;D_i)*Mult(Y_i;N_i,pi(Z_i)).

If the vector D is conditionally independent of the complete Z vector given
admitted H/source, and Z_i are conditionally independent with common H-only
activity law p_theta(z|H_i), integrating the source-shared nuisance gives

 p(Y_A vector|H)=p(N vector|H)
                 *product_i sum_z p_theta(z|H_i)Mult(Y_i;N_i,pi(z)).

Integrating T correlates totals across supports; it cannot enter allocation
factors. U_i may be Gamma or any positive block-shared law. Arbitrary positive
L_s(H_i) changes the joint totals distribution only. Independence of D_i and
Z_i separately is weaker than the required vector independence. This proof is
conditional on lawful complete-block observation; informative block selection
requires its own assumption. Auxiliary nuisance cancellation does not make the
target native mean valid if fresh-source target capture depends on H/Z.

Gene-private Xi is different. Take two genes, pi=(1/2,1/2), D=1, and
independent Xi_a~Gamma(1,1). Then the two counts are independent geometric NB
with equal probability parameters. Conditional on N=2, Y_1 has probabilities
(1/3,1/3,1/3) on (0,1,2), whereas Binomial(2,1/2) gives (1/4,1/2,1/4).
This is a direct failure of the multinomial assumption, even without a source
effect and with complete observations.

## Arbitrary missing genes: explicit counterexample

Let two programme states have prior probability1/2, D=1, and three auxiliary
gene proportions pi(0)=(.6,.2,.2), pi(1)=(.05,.15,.8). Observe only genes1,2.
Their subset masses are q_O(0)=.8 and q_O(1)=.2; within-subset first-gene
probabilities are .75 and .25. For observed total N_O=1,

 P(Z=1|N_O=1)=.2 exp(-.2)/[.8 exp(-.8)+.2 exp(-.2)]
             =.31296489523166265.

Consequently P(Y_1=1|N_O=1)=.5935175523841687. Naively renormalizing pi over
the observed subset and retaining the original H prior predicts .5, which is
wrong. Unknown shared source variation additionally enters the updated weights
through E[D exp(-D q_O(z))]. Missing counts are neither observed zeros nor an
available full-block total. If q_O is programme-independent, a restricted
subset cancellation can hold; arbitrary subsets have no such guarantee.

The binary three-factorial-moment reconstruction is correct at an admissible
fixed H with nondegenerate activity and N>=3 independent of Z under the full
block law. It is population identifiability up to state permutation. It does
not supply repeated conditional expectations for unique continuous H values,
finite-sample stability, target amplitudes without target RNA, or real benefit.
The identical conditional-teacher/free-native-head comparison remains necessary.
