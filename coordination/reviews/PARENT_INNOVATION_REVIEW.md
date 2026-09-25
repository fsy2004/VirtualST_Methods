# Constructive parent review: finite report losses and unseen supports

2026-09-25. This is a bounded conceptual input to the guidance hub and innovation branch, not a selected method or experiment. D057's joint-mass/Brier proposal remains revisable. No scientific code, patient outcomes, calibration, simulation, or server was run. The derivation below was worked out by the parent; cited sources establish inherited concepts rather than certify this proposed application.

## What the proposed loss identifies

Fix a finite report bank Q with positive weights pi_Q and a residual dictionary e_1,...,e_L. Let z_Q(e) be the indicator that report Q is good under field e, and Z_{Q,l}=z_Q(e_l). A conditional distribution with simplex masses w(x) predicts r(x,Q)=(Zw(x))_Q. For an observed field e the report loss is

    L(w,e) = sum_Q pi_Q ((Zw)_Q-z_Q(e))^2
           = w^T Z^T D Z w - 2 w^T Z^T D z(e) + z(e)^T D z(e),
    D = diag(pi_Q).

Define phi(e)=(sqrt(pi_Q) z_Q(e))_Q and k(e,e')=sum_Q pi_Q z_Q(e)z_Q(e'). Then L(w,e)=||E_{P_w}phi(E)-phi(e)||^2. Its conditional population excess relative to the unconstrained optimal feature mean is ||E_{P_w}phi(E)-E[phi(E)|x]||^2. If the true feature mean is outside the attainable convex hull, the constrained optimum is a projection; do not claim well-specification automatically.

Thus probability mass plus this loss is an event-feature mean regression/kernel-score construction. It is proper for the elicited event probabilities. It is not automatically strictly proper for the full field distribution. For a finite dictionary, uniqueness depends on affine identifiability of its Z columns; it should not be declared impossible in every finite case either.

The obstruction is explicit. If v is nonzero, Zv=0 and 1^Tv=0, and w+tv and w-tv stay in the simplex, the two distributions have identical bank predictions and bank losses for every observation. For an unseen report with vector z_new, their probabilities differ by 2t z_new^T v whenever that expression is nonzero. A flexible risk learner constrained to the same attainable polytope can represent exactly the same bank predictions. This fixed-object equivalence does not prove that all learning algorithms, regularizers or out-of-bank generalization are equivalent.

## Literature that changes the improvement obligation

Gneiting and Raftery (2007), *Strictly Proper Scoring Rules, Prediction, and Estimation*, establishes kernel-derived proper scores in section5 (Theorem4/Eq28 and positive-definite form Eq37); binary Brier and energy constructions are already in that framework. Read depth: those sections and examples, not every proof. [Author-hosted paper](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf).

Park and Muandet (2020), *A Measure-Theoretic Approach to Kernel Conditional Mean Embeddings*, gives a conditional-expectation definition and regression interpretation. This supports treating the feature-mean perspective as inherited machinery. Read depth: abstract/introduction and section3 discussion; general consistency assumptions and all proofs were not independently checked. [arXiv2002.03689v3](https://arxiv.org/html/2002.03689v3).

Kundu and Linero (2026-08-08 preprint v1), *Conditional Distribution Estimation for Functional Responses with Random Forests*, is a particularly close new comparator: conditional weighted distributions over observed functions, MMD-based tree splits, and Sobolev/operator-induced kernels are stated in its abstract and introduction. Read depth: metadata, abstract and introduction; theoretical and empirical claims remain author claims, not independently verified results. Its existence makes an operator-weighted distribution alone an insufficient novelty distinction; it does not prove absorption of every N3 estimator. [arXiv2608.08247v1](https://arxiv.org/html/2608.08247v1).

## Constructive direction for the branch

The useful question is what task structure reduces uncertainty about the unseen event probabilities, and why learning that structure is more effective than a strong comparator with the same information. Changing physical query supports, patient-shared errors, local aggregation, and the measurement operator are possible sources of structure. None is automatically a contribution. Give the comparator access to the same operator, features, physical constraints, functionals, capacity and search budget.

For each candidate, write (i) the replaced assumption or learning rule; (ii) an explicit pair of observable training regimes under which the new rule makes a different, defensible prediction; (iii) a generalization or sample-efficiency consequence with assumptions; and (iv) a counterexample where the benefit vanishes or reverses. A finite event nullspace should lead to a scientifically motivated structural choice, not an arbitrary regularizer chosen to win a toy. If full-field fitting already identifies the relevant directions, explain what objective or estimator change still helps. If an integrated GP, structured risk learner, functional distributional forest or neural process absorbs the rule, revise the central mechanism rather than relabeling it.

Do not block conceptual work on a new source or defect audit. Separately retain the need for real patient-level confirmation before claiming a useful method advantage. The guidance hub owns the final L2/L3 choice; this note is a scoped critical and constructive input.
