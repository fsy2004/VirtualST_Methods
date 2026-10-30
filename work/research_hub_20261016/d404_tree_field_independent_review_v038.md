# D404 correlated tree-field independent review V038

Status: EXACT_DECLARED_TREE_INFERENCE_APPROVED; ROOT_CONVENTION_AND_DUPLICATE_EVIDENCE_CLAIM_NEED_BOUNDED_REPAIR. Constructive read-only review. No programs, fitting, scientific data, simulations, or source changes.

Snapshot: 2026-10-30T23:24:26.5763594+08:00. Owner Markdown SHA256 `d120c9f3b5d5128ec02caa02d7cba4b495309a2ab104a53ed5ef21e088d08d8f`; JSON SHA256 `8220ed2f971b418bca92ef8ca9a9d2b027913a7b62ec8566f501bbaaf3883b35f`. This review stops at that snapshot. Earlier independent hierarchy and plug-in versions are construction history/controls, not the selected predictor.

Primary reading performed: Kschischang, Frey and Loeliger (2001), Section II A-C, author-hosted PDF pages 3-5, https://www.isiweb.ee.ethz.ch/papers/arch/aloe-2001-1.pdf . These sections derive marginalization by distributivity and all-marginal message passing on cycle-free factor graphs. They support the inference method, not the biological tree, AR emissions, data adequacy, or novelty. The mathematical specialization below is independently reconstructed.

## Exact normalized field law and conditioning

Condition first on a field-level J=l. With root r and directed geometry tree, the joint law is

p(l,C,H)=omega_l p_l(C_r) N(H_r;m_Cr,V0) product_(j->i) {T_l(C_j,C_i;d_i) N(H_i;m_Ci+R_i(H_j-m_Cj),Q_i)}.

Every transition row sums to one and every Gaussian is normalized in its child observation. Integrating a leaf H_i and summing its state eliminates that leaf; induction gives total mass omega_l and then one after summing l. Positive covariance and finite parameter bounds make this a proper density. No independence of neighboring H conditional only on C is asserted: the normalized AR emissions are precisely a dependence model.

The special transition T_l(a,b)=rho 1[a=b]+(1-rho)p_lb preserves p_l. Consequently state marginals are p_l at every node. It is also reversible: p_la T_l(a,b)=p_lb T_l(b,a). This does not by itself make the H residual process stationary or the full model root-independent.

Given J=l and observed H, let psi_l,r(b)=p_lb N(H_r;m_b,V0), E_l,ji(a,b)=T_l(a,b;d_i) N(H_i;m_b+R_i(H_j-m_a),Q_i), and A_i(b)=product_(c child i)u_c(b). The owner's upward messages u_i(a)=sum_b E_l,ji(a,b) A_i(b), and root likelihood Z_l=sum_b psi_l,r(b)A_r(b), are correct. Define v_r=psi_l,r and v_i(b)=sum_a v_j(a) E_l,ji(a,b) product_(c child j,c!=i)u_c(a). Then gamma_li(b)=v_i(b)A_i(b)/Z_l is the exact node marginal.

The exact edge marginal, not explicitly written in the snapshot, is

xi_l,ji(a,b)=v_j(a) [product_(c child j,c!=i)u_c(a)] E_l,ji(a,b) A_i(b)/Z_l.

Summing b gives gamma_lj(a), summing a gives gamma_li(b), and summing a,b gives one. Final node and edge marginals are sum_l W_l gamma_li and sum_l W_l xi_l,ji with W_l=omega_l Z_l/sum_m omega_m Z_m. Condition on J BEFORE running tree messages, then mix complete likelihoods/marginals. Mixing individual edge factors or messages with omega first would allow inconsistent global composition states and is a different model. Keep all log normalizers when computing Z_l, even if local messages are rescaled.

If E[Y_ig|C,H,J]=a_Cig, the exact native mean under this law is mu_ig=sum_k Gamma_ik a_kg. A Poisson observation distribution is unnecessary for this conditional-mean identity or outer native-MSE training. A conventional RNA-assisted likelihood learner must separately declare its count distribution; multiplying its local count factors into the state potentials is valid for that declared joint law. Query removes all RNA factors.

## Substantive repair 1: arbitrary-root observation variance

The snapshot fixes root residual covariance V0=vI, edge coefficient r(d), and edge innovation Q=qI independent of d. A child residual then has covariance r(d)^2 V_parent+qI. This generally differs from V0 and depends on depth/edge lengths. A two-node, one-state example already exposes the issue: one endpoint has marginal variance v and the other r^2 v+q. Reversing the smallest-ID root swaps their distributions, even with unchanged geometry and observations. With multiple states, that arbitrary label choice can affect state posteriors and native predictions. The law is still normalized; this is a modeling dependence, not an inference error. Saving the root convention makes it reproducible, not scientifically invariant.

Usable complete repair if root invariance is desired: use one shared SPD V0 and set Q(d)=V0-R(d)V0 R(d)' while requiring R(d)V0 to be symmetric. For the selected scalar R=r(d)I, this is simply Q(d)=(1-r(d)^2)V0. The residual Gaussian transition is then stationary and reversible, and so is the existing state transition. Hence the combined (C,H-m_C) edge law satisfies detailed balance and the undirected-tree joint no longer depends on the computational root. Different edge lengths may have different r while sharing the same marginal V0. Learn v,r0,ell with r0 bounded strictly below one; no independently free q remains in this repaired family.

Alternatively retain q independent of r,v and explicitly accept the directed root/variance model. Then root-direction sensitivity is part of the candidate's approximation error; do not describe rerooting as merely an alternative message schedule for the same law. If one averages a finite set of directed root models, that defines a normalized mixture with another saved latent index and exact finite inference, but adds cost and another prior instead of proving root invariance.

## Substantive repair 2: innovations do not guarantee duplicate invariance

For a KNOWN equal endpoint state a=b and r=1 in the limiting edge formula, the child mean reduces to H_parent, so that emission no longer depends on the shared m_a. That conditional statement is correct. With latent endpoint states, however, marginalizing the edge introduces T_l(a,a), alternative-transition likelihoods, and composition evidence W_l. A repeated-looking descriptor need not contribute zero state evidence, even at the r->1 limit.

Concrete algebraic counterexample: one composition node, p=(0.9,0.1), rho=0, state means (-5,5), scalar q=1, r=0.99, observations H_parent=H_child=0, and any shared root variance v>0. Root Gaussian likelihoods are equal, so parent-alone posterior odds are 9:1. Same-state edge Gaussian means are (-0.05,0.05), giving the same density phi to both diagonal edges. Cross-state means are approximately +/-9.95, giving a much smaller common density psi. After observing the equal-looking child, parent posterior odds are exactly

9 * (0.9*phi+0.1*psi)/(0.1*phi+0.9*psi),

which tends to 81:1 as psi/phi tends to zero. Both r<1 and q>0 are strictly inside the admitted family. This is not a numerical run. The child reweights likely same-state paths by their transition probabilities. For rho>0 the same phenomenon remains with T(a,a)=rho+(1-rho)p_a, though it can be smaller. Mixing J can add a second level of repeated composition evidence.

Therefore the defensible mechanism statement is: the AR law models conditional innovations and can reduce the conditional emission evidence from correlated supports; it does not ensure invariance to physical duplicates or remove all state/composition evidence from repeated descriptors. Actual duplicate observations require a different observation contract. If two records truly refer to the same native support and same H observation, deduplicate them by exact observation/support identity before graph construction, or represent an alias deterministically from its original observation. Do not create a second biological state draw for that alias. Geometry/image overlap alone does not prove exact duplicate identity, so no threshold-based deletion is authorized by this repair. Distinct spatial supports may legitimately provide transition evidence even with equal descriptors.

The original r=1 discussion is a limit outside the saved parameter boundary, not a permitted exact-zero-innovation construction. In the stationary root-invariant repair, q(d)=(1-r^2)v tends to zero as r->1; the singular duplicate limit must not be silently substituted into positive-density message formulas. At every saved r<1, the model remains a positive normalized law with a potentially informative innovation.

## Finite learning graph and what it establishes

The complete current graph is legitimate supervised learning: fixed geometry builds the tree; learned parameters produce H-only E, upward/downward messages, Z_l, W_l, Gamma and mu; Y appears in the outer native-MSE loss. Parameter gradients must propagate through both message passes, component likelihood normalizers and composition weights. For a parameter differential, dGamma_i=sum_l W_l dgamma_li + Cov_W(gamma_li,dlog omega_l+dlog Z_l). Detaching the latter term changes the estimator. The extra eta negative H loglikelihood and ridge define a composite objective, not an exact joint likelihood or evidence bound.

A genuinely held source cannot influence initialization, finite training schedule, model choice, calibration or stopping through its RNA. All fitting-source RNA training the shared parameters is compatible with H-only deployment. Fixed finite updates through exact finite-state inference produce a complete predictor; exact inference does not establish adequate fitting, identifiability of state meanings, correct target priors, or superior native risk. Group/source units remain the uncertainty units, and endpoint missingness must retain the previously specified full-support inclusion or explicitly observed-support convention.

The density is conditional on a lawful geometry design. Geometry-only tree construction, root/ties, distance units, preprocessing, state ordering, positivity transformations, endpoint masks and all terminal parameters belong in saved state. They are not biological findings. New query geometry generates a new tree under that saved rule, so structural sensitivity is part of deployment. A count state mean invariant only under a correctly specified fitting law cannot be transported across an invisible conditional/capture shift by adding tree messages.

## Strongest competitors and limited disposition

A switching-state autoregressive tree with the SAME law, parameters and exact messages is an identity control and must tie. The distinct conventional estimator learns that SAME family by its declared joint likelihood, with equally provisioned fitting-only native-mean calibration and finite optimization opportunity. The candidate's changed operation is endpoint-oriented fitting through the complete H-only tree posterior. Familiar tree inference is a computational foundation, not an automatic veto on useful estimation improvements; neither does reusing it establish an improvement.

Independent hierarchy removal requires rho=0, r0=0 and equal root/edge covariances. Setting r0=0 alone leaves state persistence; setting rho=0 alone leaves autoregressive H dependence. A matched state-only HMT, AR-only removal, and root-stationary repair isolate these different operations. They should not be grouped into one vaguely weaker independent comparator.

The strong distinct full-field predictor receives all lawful H, coordinates, field size, the same geometry tree/edges and source-equal native supervision. A graph/context regressor with access to the whole field may reproduce innovations, state persistence or more general interactions without the selected latent law. Equal finite selection/accounting is needed; denying global context or tree geometry would weaken that control. Candidate utility remains a finite-sample approximation/estimation hypothesis against it and the conventional same-family learner.

Disposition: exact fixed-J tree marginalization and native-mean readout pass. Prefer the stationary reversible residual repair if arbitrary-ID root effects have no intended meaning, and replace the duplicate-evidence assertion by the conditional-innovation statement above. This closes a declared normalized dependence model, not a claim that real tissue follows a tree, that overlapping windows are independent innovations, or that the original scientific outcomes have been achieved. No further audit or experiment was performed.
